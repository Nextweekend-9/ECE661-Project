"""Verify DenseNet-121 (CIFAR-10) clean accuracy on the official test split.

Run from the repository root:
    python scripts/eval_densenet_clean_accuracy.py
"""

import torch

from datasets.cifar10 import load_cifar10_splits, make_dataloader
from models.densenet import DenseNet121CIFAR10


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print("Device:", device)

    splits = load_cifar10_splits(download=True)
    loader = make_dataloader(splits.test, batch_size=256, shuffle=False, num_workers=2)

    model = DenseNet121CIFAR10(pretrained=True).freeze().to(device)

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.numel()

    accuracy = correct / total
    print(f"DenseNet-121 (CIFAR-10) clean test accuracy: {accuracy:.4f} ({correct}/{total})")


if __name__ == "__main__":
    main()
