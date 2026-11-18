"""Verify the DenseNet-121 CIFAR-10 baseline on the validation split.

Uses the official torchvision CIFAR-10 pipeline and our shared stratified
split, and measures clean accuracy under two preprocessing variants:

  raw32   -- raw 32x32 pixels, the setting our patch attacks operate in.
  resize  -- Resize(36, bilinear) + CenterCrop(32), the transform the
             upstream author validated with (timm crop_pct=0.875).

The validation split is carved out of the 50,000-image training split, which
this checkpoint was trained on, so these numbers are inflated and cannot
confirm the upstream 0.9391 claim. They are comparable to each other, which
is what isolates the preprocessing effect.

Run from the repository root:
    python scripts/verify_densenet_baseline.py
"""

import torch
import torch.nn.functional as F

from datasets.cifar10 import load_cifar10_splits, make_dataloader
from models.densenet import DenseNet121CIFAR10

RESIZE_TO = 36
CROP_TO = 32


def resize_center_crop(images: torch.Tensor) -> torch.Tensor:
    """Apply the upstream eval transform to a batch of [0, 1] images."""
    resized = F.interpolate(
        images, size=RESIZE_TO, mode="bilinear", align_corners=False, antialias=True,
    )
    offset = (RESIZE_TO - CROP_TO) // 2
    return resized[:, :, offset:offset + CROP_TO, offset:offset + CROP_TO]


@torch.no_grad()
def accuracy(model, loader, device, transform=None) -> tuple[int, int]:
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if transform is not None:
            images = transform(images)
        correct += (model(images).argmax(dim=1) == labels).sum().item()
        total += labels.numel()
    return correct, total


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print("Device:", device)

    splits = load_cifar10_splits(download=True)
    loader = make_dataloader(splits.val, batch_size=256, shuffle=False, num_workers=2)
    print(f"Validation images: {len(splits.val)} (held out of the training split)")

    model = DenseNet121CIFAR10(pretrained=True).freeze().to(device)

    for name, transform in (("raw32", None), ("resize36+crop32", resize_center_crop)):
        correct, total = accuracy(model, loader, device, transform)
        print(f"  {name:>16}: {correct / total:.4f} ({correct}/{total})")

    print(
        "\nNote: the validation split is training data for this checkpoint, so these\n"
        "numbers are inflated. See docs/densenet-baseline-notes.md."
    )


if __name__ == "__main__":
    main()
