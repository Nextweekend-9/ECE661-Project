"""CIFAR-10 ResNet-18 with normalization of raw RGB pixel inputs."""

import torch
from torch import nn
from torchvision.models import resnet18


class CIFARResNet18(nn.Module):
    """Map float32 RGB images of shape [B, 3, 32, 32] in [0, 1] to logits."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor((0.4914, 0.4822, 0.4465)).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.2023, 0.1994, 0.2010)).view(1, 3, 1, 1))

        self.backbone = resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.backbone.maxpool = nn.Identity()
        self.backbone.fc = nn.Linear(512, 10)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Normalize unmodified pixel-space images and return raw class logits."""
        return self.backbone((images - self.mean) / self.std)
