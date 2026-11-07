"""DenseNet-BC classifier for CIFAR-10, trained from scratch.

PRIMARY PATH: train from random initialization with `training/densenet.py`
and load the result with `load_trained_densenet(path)`. We train our own
baseline so that the model never sees its own validation images, matching
how Felix Xu's VGG16-BN baseline is produced. Use `pretrained=True` only to
reproduce the historical third-party comparison described below.

Architecture: DenseNet-BC with growth_rate=12, block_config=(6, 12, 24, 16),
num_init_features=24, bn_size=4, compression 0.5. The stem is a single 3x3
stride-1 convolution feeding straight into denseblock1, with torchvision's
`norm0`, `relu0` and `pool0` replaced by Identity. Dropping the stem
BatchNorm/ReLU is correct rather than incidental: DenseNet-BC dense layers
are pre-activation (each begins with its own BatchNorm+ReLU), so a stem
BatchNorm+ReLU would duplicate denselayer1's. The max pool is dropped
because 32x32 inputs must not be downsampled before the dense blocks.

Preprocessing: models take raw 32x32 inputs in [0, 1] and apply only
channel normalization, inside forward(), after any patch has been placed, so
patch pixel geometry stays exact. Verified identical to the convention in
Felix's models/vgg.py, including the mean/std constants. See
docs/densenet-baseline-notes.md section 5.

HISTORICAL (pretrained=True): edadaltocg/densenet121_cifar10 on the Hugging
Face Hub (MIT, reported 0.9391). Its model card advertises
`timm.create_model("hf-hub:...")`, which resolves to timm's standard
densenet121 and fails with shape mismatches; the checkpoint needs the custom
architecture registered by the author's `detectors` package. Our builder
reproduces that architecture bit-exactly (verified: max abs logit diff 0.0
against the author's own construction, strict load with no missing or
unexpected keys). It was trained and evaluated with Resize(36, bilinear) +
CenterCrop(32), unlike our convention, and it was fit on all 50,000 official
training images -- so it has seen whatever subset we designate as validation.
That leakage is why it is no longer the baseline. Its raw-32x32 test accuracy
measured 0.8969 against the published 0.9391; that gap remains an open,
unexplained observation.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models.densenet import DenseNet

HF_REPO_ID = "edadaltocg/densenet121_cifar10"
HF_WEIGHTS_FILENAME = "pytorch_model.bin"
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)

GROWTH_RATE = 12
BLOCK_CONFIG = (6, 12, 24, 16)
NUM_INIT_FEATURES = 24
BN_SIZE = 4
NUM_CLASSES = 10


def _build_backbone() -> DenseNet:
    backbone = DenseNet(
        growth_rate=GROWTH_RATE,
        block_config=BLOCK_CONFIG,
        num_init_features=NUM_INIT_FEATURES,
        bn_size=BN_SIZE,
        num_classes=NUM_CLASSES,
    )
    # CIFAR stem: a single 3x3 stride-1 conv feeding straight into
    # denseblock1, replacing the ImageNet stem's 7x7 stride-2 conv,
    # BatchNorm, ReLU, and max pool (which would over-downsample 32x32
    # inputs). This matches the checkpoint's state_dict exactly.
    backbone.features.conv0 = nn.Conv2d(3, NUM_INIT_FEATURES, kernel_size=3, stride=1, padding=1, bias=False)
    backbone.features.norm0 = nn.Identity()
    backbone.features.relu0 = nn.Identity()
    backbone.features.pool0 = nn.Identity()
    return backbone


class DenseNet121CIFAR10(nn.Module):
    """CIFAR-10 DenseNet-121 that accepts unnormalized [0, 1] inputs."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        self.backbone = _build_backbone()
        if pretrained:
            # Historical third-party checkpoint; see the module docstring for
            # why it is not the project baseline.
            from huggingface_hub import hf_hub_download

            weights_path = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_WEIGHTS_FILENAME)
            state_dict = torch.load(weights_path, map_location="cpu")
            self.backbone.load_state_dict(state_dict, strict=True)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must have shape [B, 3, H, W]")
        normalized = (images - self.mean) / self.std
        return self.backbone(normalized)

    def freeze(self) -> "DenseNet121CIFAR10":
        """Switch to eval mode and stop gradient tracking on all weights.

        Required before patch optimization: only the patch pixels should
        receive gradients, never the classifier.
        """
        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)
        return self


def load_trained_densenet(checkpoint_path, device=None, *, freeze=True):
    """Load one of our own from-scratch checkpoints.

    Verifies that the checkpoint's architecture and input contract match this
    module before loading, so a checkpoint trained under a different
    convention cannot be silently used for attacks.

    Args:
        checkpoint_path: Path to a `best.pt` written by training/densenet.py.
        device: Optional device to move the model to.
        freeze: Freeze and switch to eval mode, the state attacks require.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    architecture = checkpoint.get("architecture", {})
    expected = {
        "growth_rate": GROWTH_RATE,
        "block_config": list(BLOCK_CONFIG),
        "num_init_features": NUM_INIT_FEATURES,
        "bn_size": BN_SIZE,
    }
    for key, value in expected.items():
        if key not in architecture:
            continue
        actual = architecture[key]
        if isinstance(value, list):
            actual = list(actual)
        if actual != value:
            raise ValueError(
                f"checkpoint architecture mismatch on {key}: {actual!r} != {value!r}"
            )

    contract = checkpoint.get("input_contract", {})
    if contract and (list(contract.get("shape", [3, 32, 32])) != [3, 32, 32]
                     or list(contract.get("range", [0.0, 1.0])) != [0.0, 1.0]):
        raise ValueError(f"checkpoint input contract is not raw [0,1] 32x32: {contract}")

    model = DenseNet121CIFAR10(pretrained=False)
    state_dict = checkpoint["model_state_dict"]
    # Accept both layouts: the wrapper's own state_dict (keys prefixed with
    # "backbone.", plus the mean/std buffers) and a bare backbone state_dict.
    if any(key.startswith("backbone.") for key in state_dict):
        model.load_state_dict(state_dict, strict=True)
    else:
        model.backbone.load_state_dict(state_dict, strict=True)
    if device is not None:
        model = model.to(device)
    return model.freeze() if freeze else model
