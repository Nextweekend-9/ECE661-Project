"""Untargeted patch evaluation with a matched random-patch control."""

import torch
from torch import nn

from attacks.patch import apply_patch


def evaluate_untargeted(
    classifier: nn.Module,
    loader,
    learned_patch: torch.Tensor,
    random_patch: torch.Tensor,
    *,
    location: tuple[int, int],
    device: torch.device | str,
) -> dict[str, int | float | None]:
    """Evaluate both fixed-location patches on the same labeled image stream.

    Images and patches are unnormalized pixels in [0, 1]. The classifier handles
    normalization. Untargeted ASR counts incorrect patched predictions only for
    images classified correctly before patching. Both patches share that clean
    eligibility denominator. ASR is None when no clean prediction is correct.
    """
    if not isinstance(learned_patch, torch.Tensor) or not isinstance(random_patch, torch.Tensor):
        raise TypeError("both patches must be tensors")
    if learned_patch.ndim != 3 or learned_patch.shape != random_patch.shape:
        raise ValueError("patches must have identical [C, h, w] shapes")
    if learned_patch.dtype != random_patch.dtype or not learned_patch.is_floating_point():
        raise TypeError("patches must have the same floating-point dtype")
    for patch in (learned_patch, random_patch):
        if not torch.isfinite(patch).all() or patch.min() < 0 or patch.max() > 1:
            raise ValueError("patch pixels must be finite and in [0, 1]")
    if (not isinstance(location, tuple) or len(location) != 2
            or any(type(coordinate) is not int for coordinate in location)):
        raise ValueError("location must be an integer (top, left) tuple")

    learned_patch = learned_patch.to(device)
    random_patch = random_patch.to(device)
    was_training = classifier.training
    classifier.eval()
    total = clean_correct = learned_correct = random_correct = 0
    learned_successes = random_successes = 0
    try:
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                if labels.shape != (len(images),):
                    raise ValueError("labels must have shape [B]")
                locations = torch.tensor(location, dtype=torch.long).view(1, 2).expand(len(images), 2)
                clean_predictions = classifier(images).argmax(1)
                learned_predictions = classifier(
                    apply_patch(images, learned_patch, locations=locations)
                ).argmax(1)
                random_predictions = classifier(
                    apply_patch(images, random_patch, locations=locations)
                ).argmax(1)
                eligible = clean_predictions == labels
                total += len(labels)
                clean_correct += eligible.sum().item()
                learned_correct += (learned_predictions == labels).sum().item()
                random_correct += (random_predictions == labels).sum().item()
                learned_successes += (eligible & (learned_predictions != labels)).sum().item()
                random_successes += (eligible & (random_predictions != labels)).sum().item()
        if total == 0:
            raise ValueError("Cannot evaluate an empty loader")
        return {
            "total_samples": total,
            "clean_correct": clean_correct,
            "learned_successes": learned_successes,
            "random_successes": random_successes,
            "learned_asr": learned_successes / clean_correct if clean_correct else None,
            "random_asr": random_successes / clean_correct if clean_correct else None,
            "clean_accuracy": clean_correct / total,
            "learned_accuracy": learned_correct / total,
            "random_accuracy": random_correct / total,
        }
    finally:
        classifier.train(was_training)
