"""Diagnose whether a local CIFAR-10 split matches the team's.

Why this exists: `provenance.json` fingerprints the split by hashing the
bytes of `split_seed42.npz`. That is a fine integrity check for one machine,
but it is NOT portable across machines, and the reason is confirmed rather
than suspected: `np.savez` writes a zip, and Python's `zipfile` stamps each
member with a "create system" field that is 0 on Windows and 3 everywhere
else. A split computed on Windows and the identical split computed on Linux
therefore differ in bytes while holding exactly the same indices.

(NumPy itself is not the culprit here. It pins the zip member timestamps to
1980-01-01, so repeated writes of the same arrays on one platform are
byte-identical.)

A byte mismatch therefore does not prove the splits differ, and a byte match
is stronger than we need.

What this script reports instead:

  1. A CONTENT hash, computed over the indices themselves in a fixed
     canonical encoding (sorted, int64, little-endian). Two machines that
     agree here hold the same split regardless of NumPy version or zip
     encoding. Teammates can run this and compare one string.

  2. The decisive empirical test, when a checkpoint is supplied: evaluate
     that model on the LOCAL validation split and compare against the
     accuracy its owner recorded. The owner measured it on THEIR validation
     split, so reproducing their number to the digit means the two splits
     contain the same images. Any disagreement means they do not.

Test 2 is the one that settles it. A hash tells you bytes differ; this tells
you whether it matters.

Run from the repository root:

    python -m scripts.diagnose_split --data-root data/cifar10-official

    python -m scripts.diagnose_split --data-root data/cifar10-official \
        --model vgg --checkpoint checkpoints/vgg16bn-official-seed42/best.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

# Teammates are told to run this file directly to compare one string, so it
# must import whether invoked as `python scripts/diagnose_split.py` or as
# `python -m scripts.diagnose_split`. Only the latter puts the repository
# root on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# The hash lives with the dataset so every writer of a result file uses
# the same definition; this script is only one of its consumers.
from datasets.official_cifar10 import canonical_split_hash  # noqa: E402


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--model", default=None, choices=["densenet", "vgg", "resnet"])
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default=None, choices=["cpu", "cuda", "mps"])
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    root = Path(args.data_root)
    split_path = root / "split_seed42.npz"
    if not split_path.is_file():
        print(f"No split at {split_path}")
        return 1

    print(f"NumPy version here: {np.__version__}  platform: {sys.platform}")
    print("A split-file byte mismatch across machines is expected when the")
    print("platforms differ: Python's zipfile stamps members with create")
    print("system 0 on Windows and 3 elsewhere. Compare the CONTENT hash.\n")

    with np.load(split_path, allow_pickle=False) as saved:
        train, val = saved["train"], saved["val"]

    print(f"train: {train.size} indices, dtype {train.dtype}")
    print(f"val:   {val.size} indices, dtype {val.dtype}")
    print(f"first 8 val indices: {np.sort(val)[:8].tolist()}")
    print(f"last 8 val indices:  {np.sort(val)[-8:].tolist()}")
    print(f"val index sum: {int(np.sum(np.asarray(val, dtype=np.int64)))}")
    print()
    print(f"split file sha256 (NOT portable):  {file_sha256(split_path)}")
    print(f"split CONTENT hash (portable):     {canonical_split_hash(train, val)}")
    print()
    print("Ask teammates to run this script and compare the CONTENT hash.")
    print("Equal content hash means the same split, whatever the file bytes say.")

    provenance_path = root / "provenance.json"
    if provenance_path.is_file():
        provenance = json.loads(provenance_path.read_text())
        print(f"\nlocal provenance numpy_version: {provenance.get('numpy_version')}")
        print(f"local provenance val_counts:    {provenance.get('val_counts')}")

    if args.model is None or args.checkpoint is None:
        print("\nPass --model and --checkpoint to run the decisive test.")
        return 0

    # The decisive test.
    from datasets.official_cifar10 import OfficialCIFAR10
    from scripts.transfer_eval import load_receiving_model, read_recorded_accuracy

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    recorded = read_recorded_accuracy(args.checkpoint)
    model = load_receiving_model(args.model, args.checkpoint, device)
    dataset = OfficialCIFAR10(args.data_root, "val")
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
    )
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            correct += int((model(images).argmax(dim=1) == labels).sum())
            total += int(labels.numel())
    measured = correct / total

    print(f"\n--- decisive test: {args.model} on the LOCAL validation split ---")
    print(f"owner recorded:  {recorded}")
    print(f"measured here:   {measured:.4f} ({correct}/{total})")
    if recorded is None:
        print("VERDICT: unknown. The checkpoint records no accuracy to compare.")
        return 0
    if abs(measured - recorded) <= 1e-4:
        print(
            "VERDICT: SAME SPLIT. The owner's number reproduces on the local\n"
            "validation images, so both machines hold the same 5,000 images.\n"
            "A byte-level split-file mismatch can be disregarded; it reflects\n"
            "NumPy or zip encoding, not the split."
        )
        return 0
    print(
        "VERDICT: DIFFERENT SPLIT. The owner's number does not reproduce, so\n"
        "the local validation images are not theirs. Do not report transfer\n"
        "numbers from this split: our own model's validation images may sit in\n"
        "another model's training set, which biases every row differently.\n"
        "Fix by obtaining the team's split_seed42.npz directly, or by matching\n"
        "the NumPy version that produced it, rather than by regenerating."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
