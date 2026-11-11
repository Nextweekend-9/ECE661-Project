"""Persist the per-image predictions and learned patches behind each result.

The proposal lists "learned patch images" and "clean and patched
predictions" among the deliverables, and until now neither was written out:
result files held counts only, and the placement experiment discarded the
patches it trained. Counts are enough to recompute every ASR already
reported, but they are not enough to do anything the original run did not
anticipate -- a confusion matrix, a common clean-correct subset across
models, a per-class breakdown, or a check of someone else's arithmetic.

Two formats, chosen for what they have to survive:

  Predictions go to a compressed .npz of int8 vectors. CIFAR-10 labels fit
  in int8, the vectors are highly repetitive, and npz keeps them named and
  in one file per run. A CSV of 5,000 rows per case would be larger and
  slower to load for no gain, since nothing reads these by eye.

  Patches go to a .pt holding the raw [C,H,W] float tensor, plus a PNG
  rendered at a fixed magnification with nearest-neighbour sampling. The
  tensor is what reproduces an experiment; the PNG is what goes in the
  report. A 7x7 patch displayed at its native size is invisible, and smooth
  interpolation would misrepresent it as a continuous image rather than 49
  optimized pixels.

Every file carries the provenance of the run that produced it, so a stray
copy can still be traced to its checkpoint and split.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

PATCH_ZOOM = 24


def _as_int8(tensor):
    array = np.asarray(tensor.detach().cpu() if torch.is_tensor(tensor) else tensor)
    if array.ndim != 1:
        raise ValueError("prediction vectors must be 1-D")
    if array.min() < -128 or array.max() > 127:
        raise ValueError("predictions do not fit in int8; this is not CIFAR-10")
    return array.astype(np.int8)


def save_predictions(path, *, labels, clean_predictions, cases, provenance):
    """Write one run's prediction vectors.

    Args:
        path: Destination .npz.
        labels: True labels, 1-D.
        clean_predictions: Unpatched predictions, 1-D, same length.
        cases: Mapping of case name to patched predictions, each the same
            length. Names should identify the configuration completely, e.g.
            "size-16-learned" or "target-3-size-16-control".
        provenance: JSON-serializable dict identifying the run.
    """
    labels = _as_int8(labels)
    clean = _as_int8(clean_predictions)
    if clean.shape != labels.shape:
        raise ValueError("clean predictions and labels differ in length")

    arrays = {"labels": labels, "clean": clean}
    for name, patched in cases.items():
        if name in ("labels", "clean", "provenance"):
            raise ValueError(f"case name {name!r} collides with a reserved key")
        vector = _as_int8(patched)
        if vector.shape != labels.shape:
            raise ValueError(f"case {name!r} differs in length from the labels")
        arrays[name] = vector

    # Stored as a 0-d string array so np.load returns it without a sidecar
    # file that could be separated from the data it describes.
    arrays["provenance"] = np.array(json.dumps(provenance, sort_keys=True))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def load_predictions(path):
    """Return (labels, clean, cases, provenance) from a predictions file."""
    with np.load(path, allow_pickle=False) as data:
        provenance = json.loads(str(data["provenance"]))
        labels = data["labels"].astype(np.int64)
        clean = data["clean"].astype(np.int64)
        cases = {k: data[k].astype(np.int64) for k in data.files
                 if k not in ("labels", "clean", "provenance")}
    return labels, clean, cases, provenance


def save_patch(path, patch, *, provenance, zoom=PATCH_ZOOM):
    """Write a patch tensor and a magnified PNG beside it.

    Returns (tensor_path, image_path).
    """
    if patch.ndim != 3 or patch.shape[0] != 3:
        raise ValueError("a patch must be [3, H, W]")
    low, high = float(patch.min()), float(patch.max())
    if low < 0.0 or high > 1.0:
        raise ValueError(f"patch pixels must lie in [0, 1]; got [{low}, {high}]")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"patch": patch.detach().cpu().clone(),
                "provenance": provenance}, path)

    image_path = path.with_suffix(".png")
    _write_png(image_path, patch, zoom)
    return path, image_path


def _write_png(path, patch, zoom):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pixels = patch.detach().cpu().permute(1, 2, 0).numpy()
    height, width = pixels.shape[:2]
    figure = plt.figure(figsize=(width * zoom / 100, height * zoom / 100), dpi=100)
    axes = figure.add_axes((0, 0, 1, 1))
    # Nearest neighbour: these are discrete optimized pixels, and smoothing
    # would show a texture the attack never produced.
    axes.imshow(np.clip(pixels, 0.0, 1.0), interpolation="nearest")
    axes.set_axis_off()
    figure.savefig(path, dpi=100)
    plt.close(figure)
