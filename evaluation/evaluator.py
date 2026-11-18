"""Run models over a dataset to produce the prediction records metrics consume.

Separated from `evaluation.metrics` so that metric definitions stay pure and
testable without a model, and so one forward pass can feed many metrics.

Patch application is delegated to `attacks.patch.apply_patch`, which is owned
by Yirong Xu. It is imported lazily so that the metric and placement modules
remain importable on branches where that file has not landed yet.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
from torch.utils.data import DataLoader

from evaluation.metrics import PredictionRecord

PlacementFn = Callable[[int], torch.Tensor]


def _load_apply_patch():
    try:
        from attacks.patch import apply_patch
    except ImportError as exc:  # pragma: no cover - depends on branch state
        raise ImportError(
            "attacks.patch.apply_patch is required to evaluate patched images. "
            "It lives on the shared attack interface branch; merge it before "
            "running patched evaluation."
        ) from exc
    return apply_patch


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    patch: Optional[torch.Tensor] = None,
    placement: Optional[PlacementFn] = None,
) -> PredictionRecord:
    """Run `model` over `loader`, optionally also over patched copies.

    Args:
        model: A frozen classifier taking [0, 1] images of shape [B, 3, H, W].
        loader: Yields (images, labels). Must not shuffle, so that records
            from different models stay aligned image-by-image for transfer
            comparisons.
        device: Device to run on.
        patch: Patch pixels of shape [C, h, w] in [0, 1]. When None, only
            clean predictions are collected.
        placement: Callable mapping a batch size to a [B, 2] (top, left)
            tensor. Required when `patch` is given. Build one from
            `evaluation.placement`, e.g.
            `lambda n: corner_placement(n, 32, patch_size)`.

    Returns:
        A PredictionRecord holding labels, clean predictions, and -- when a
        patch was supplied -- patched predictions, all on CPU.
    """
    if patch is not None and placement is None:
        raise ValueError("placement is required when a patch is given")

    apply_patch = _load_apply_patch() if patch is not None else None

    labels_out = []
    clean_out = []
    patched_out = []

    was_training = model.training
    model.eval()
    try:
        for images, labels in loader:
            images = images.to(device)
            labels_out.append(labels.clone())
            clean_out.append(model(images).argmax(dim=1).cpu())

            if patch is not None:
                locations = placement(images.shape[0]).to(device)
                patched_images = apply_patch(
                    images, patch.to(device=device, dtype=images.dtype), locations=locations,
                )
                patched_out.append(model(patched_images).argmax(dim=1).cpu())
    finally:
        model.train(was_training)

    return PredictionRecord(
        labels=torch.cat(labels_out),
        clean_predictions=torch.cat(clean_out),
        patched_predictions=torch.cat(patched_out) if patch is not None else None,
    )
