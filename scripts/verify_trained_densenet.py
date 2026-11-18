"""Verify a from-scratch DenseNet checkpoint reproduces its recorded accuracy.

Loads `best.pt` through models.densenet.load_trained_densenet (the same path
the patch attacks will use) and re-evaluates it on the shared official
validation split. A mismatch against the accuracy stored in the checkpoint
means the load path is lossy and the checkpoint must not be used for attacks.

Run from the repository root:

    python -m scripts.verify_trained_densenet \
        --checkpoint results/densenet-seed42/best.pt \
        --data-root data/cifar10
"""

import argparse
import sys

import torch

from datasets.official_cifar10 import OfficialCIFAR10
from models.densenet import load_trained_densenet

TOLERANCE = 1e-6


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", default="results/densenet-seed42/best.pt")
    parser.add_argument("--data-root", default="data/cifar10")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default=None, choices=["cpu", "cuda", "mps"])
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    raw = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    recorded = raw.get("val_accuracy")
    print(f"Checkpoint epoch: {raw.get('epoch')}")
    print(f"Recorded validation accuracy: {recorded}")
    print(f"Input contract: {raw.get('input_contract')}")
    print(f"Dataset provenance: {raw.get('dataset_provenance')}")

    model = load_trained_densenet(args.checkpoint, device=device)
    assert not model.training, "loaded model must be in eval mode"
    assert all(not p.requires_grad for p in model.parameters()), "model must be frozen"
    print("Load path OK: eval mode, all parameters frozen.")

    val = OfficialCIFAR10(args.data_root, "val")
    loader = torch.utils.data.DataLoader(
        val, batch_size=args.batch_size, shuffle=False, num_workers=2,
    )

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(dim=1) == labels).sum().item()
            total += labels.numel()
    measured = correct / total
    print(f"Re-measured validation accuracy: {measured:.4f} ({correct}/{total})")

    if recorded is None:
        print("WARNING: checkpoint stores no val_accuracy; cannot cross-check.")
        return 0
    delta = abs(measured - recorded)
    print(f"Delta vs recorded: {delta:.2e}")
    if delta > TOLERANCE:
        print(
            "FAIL: the re-measured accuracy does not match the value stored at "
            "training time. The checkpoint or the load path is lossy; do not use "
            "this checkpoint for attack experiments until this is explained."
        )
        return 1
    print("PASS: checkpoint round-trips exactly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
