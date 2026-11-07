"""Randomly initialized VGG16-BN adapted to CIFAR-10."""

import torch
from torch import nn


class CIFAR10Normalize(nn.Module):
    """Differentiable RGB normalization, applied exactly once inside the model.

    Constants match the existing course ResNet notebook. Buffers are stored in
    checkpoints and move with the model. Callers supply floating-point [0, 1]
    pixels; no clipping or range scan is performed here.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return (images - self.mean) / self.std


class VGG16BN(nn.Module):
    """Map float [B, 3, 32, 32] pixels in [0, 1] to [B, 10] raw logits.

    The VGG16 D configuration has 13 Conv-BN-ReLU layers in blocks of
    2/2/3/3/3, separated by five 2x2 max pools. CIFAR images finish at
    512x1x1, followed by three compact linear layers (512 -> 512 -> 512 -> 10).
    There is no ImageNet resizing, pretrained state, or output softmax.

    Apply adversarial patches BEFORE calling this model. For attacks, use
    ``model.eval().requires_grad_(False)`` but keep autograd enabled for the
    forward call so gradients still reach patch pixels.
    """

    def __init__(self) -> None:
        super().__init__()
        self.preprocess = CIFAR10Normalize()
        layers = []
        channels = 3
        for out_channels, count in ((64, 2), (128, 2), (256, 3), (512, 3), (512, 3)):
            for _ in range(count):
                layers.extend([
                    nn.Conv2d(channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                ])
                channels = out_channels
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(inplace=True), nn.Dropout(p=0.5),
            nn.Linear(512, 512), nn.ReLU(inplace=True), nn.Dropout(p=0.5),
            nn.Linear(512, 10),
        )
        # Same initialization scheme as the installed torchvision VGG.
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[0] == 0 or images.shape[1:] != (3, 32, 32):
            raise ValueError("images must have nonempty shape [B, 3, 32, 32]")
        if not images.is_floating_point():
            raise TypeError("images must be floating-point pixels in [0, 1]")
        features = self.features(self.preprocess(images))
        return self.classifier(features.flatten(1))
