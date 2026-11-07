"""Classifiers accepting unnormalized [0, 1] image tensors."""

from .vgg import CIFAR10Normalize, VGG16BN

__all__ = ["CIFAR10Normalize", "VGG16BN"]
