"""One labeled local batch: forward, cross-entropy, backward; no optimizer."""

import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader

from datasets import CourseCIFAR10
from models import VGG16BN


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--batch-size", type=int, choices=range(1, 9), default=2)
    args = parser.parse_args()

    torch.manual_seed(661)
    train = CourseCIFAR10(args.data_root, split="train")
    val = CourseCIFAR10(args.data_root, split="val")
    if (len(train), len(val)) != (45000, 5000):
        raise ValueError("Expected the original 45,000 train / 5,000 validation split")
    images, labels = next(iter(DataLoader(train, batch_size=args.batch_size, num_workers=0)))
    device = torch.device(args.device)
    model = VGG16BN().to(device).train()
    images, labels = images.to(device), labels.to(device)
    logits = model(images)
    if logits.shape != (len(labels), 10) or not torch.isfinite(logits).all():
        raise RuntimeError("Invalid logits")
    loss = nn.functional.cross_entropy(logits, labels)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss")
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError(f"Missing or non-finite gradient: {name}")
    if model.features[0].weight.grad.abs().sum() == 0:
        raise RuntimeError("Zero gradient at first convolution")
    print(f"device={device}; train={len(train)}; val={len(val)}")
    print(f"images={tuple(images.shape)}; labels={tuple(labels.shape)}; logits={tuple(logits.shape)}")
    print(f"parameters={sum(p.numel() for p in model.parameters()):,}; loss={loss.item():.6f}")
    print("PASS: one forward/loss/backward batch; no optimizer step or checkpoint written")


if __name__ == "__main__":
    main()
