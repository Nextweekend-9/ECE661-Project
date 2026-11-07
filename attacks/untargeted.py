"""One optimization step for an untargeted universal adversarial patch."""

import torch
from torch import nn

from attacks.patch import apply_patch


def optimize_untargeted_step(
    classifier: nn.Module,
    patch: torch.Tensor,
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    locations: torch.Tensor,
    optimizer: torch.optim.Optimizer,
) -> dict[str, float | int]:
    """Increase true-label cross-entropy with one shared pixel-space patch.

    Images and the initial patch contain unnormalized RGB pixels in [0, 1].
    The classifier handles its own normalization. Standard optimizers minimize,
    so the backward objective is negative cross-entropy; the returned loss is
    the positive cross-entropy measured before the update. Accuracy is likewise
    measured on the patched batch before the update, and is not attack success.
    The classifier is evaluated with frozen parameters during this step.
    """
    if not isinstance(patch, torch.Tensor) or not patch.is_leaf or not patch.requires_grad:
        raise ValueError("patch must be a learnable leaf tensor")
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    if len(parameters) != 1 or parameters[0] is not patch:
        raise ValueError("optimizer must contain only the shared patch")

    patched_images = apply_patch(images.detach(), patch, locations=locations)
    if not isinstance(labels, torch.Tensor) or labels.shape != (len(patched_images),):
        raise ValueError("labels must have shape [B]")
    if labels.dtype != torch.long:
        raise TypeError("labels must contain integer class indices")
    labels = labels.to(patched_images.device)

    model_parameters = list(classifier.parameters())
    requires_grad = [parameter.requires_grad for parameter in model_parameters]
    was_training = classifier.training
    try:
        classifier.eval()
        for parameter in model_parameters:
            parameter.requires_grad_(False)
        optimizer.zero_grad(set_to_none=True)
        logits = classifier(patched_images)
        loss = nn.functional.cross_entropy(logits, labels)
        (-loss).backward()
        optimizer.step()
        with torch.no_grad():
            patch.clamp_(0.0, 1.0)
        return {
            "loss": loss.detach().item(),
            "accuracy": (logits.detach().argmax(1) == labels).float().mean().item(),
            "num_samples": len(labels),
        }
    finally:
        for parameter, original in zip(model_parameters, requires_grad):
            parameter.requires_grad_(original)
        classifier.train(was_training)
