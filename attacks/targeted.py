"""Targeted universal pixel-patch optimization through a frozen classifier."""

import math

import torch
from torch import nn

from .patch import apply_patch


def freeze_classifier(model: nn.Module) -> nn.Module:
    """Disable parameter gradients, BatchNorm updates and dropout randomness."""
    model.eval().requires_grad_(False)
    model.zero_grad(set_to_none=True)
    return model


def require_frozen_classifier(model: nn.Module) -> None:
    if any(module.training for module in model.modules()):
        raise ValueError("Classifier and all submodules must be in evaluation mode")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("All classifier parameters must be frozen")


def fixed_locations(batch_size: int, location: tuple[int, int]) -> torch.Tensor:
    """CPU (top, left) coordinates accepted by the shared patch interface."""
    return torch.tensor(location, dtype=torch.int64).view(1, 2).repeat(batch_size, 1)


def validate_attack_settings(patch_size, location, target_class):
    if not 1 <= patch_size <= 32:
        raise ValueError("patch_size must be in [1, 32]")
    if len(location) != 2 or any(not isinstance(x, int) for x in location):
        raise ValueError("location must contain integer (top, left)")
    if any(x < 0 or x + patch_size > 32 for x in location):
        raise ValueError("Patch location must be entirely within the 32x32 image")
    if not 0 <= target_class <= 9:
        raise ValueError("target_class must be in [0, 9]")


def patch_statistics(patch: torch.Tensor) -> dict:
    values = patch.detach()
    return {
        "patch_min": values.min().item(), "patch_max": values.max().item(),
        "patch_mean": values.mean().item(), "patch_std": values.std(unbiased=False).item(),
        "boundary_fraction": ((values == 0) | (values == 1)).float().mean().item(),
    }


@torch.no_grad()
def targeted_loss(model, loader, patch, *, target_class, location, device):
    """Mean targeted CE on a fixed, labeled non-target TRAINING probe."""
    require_frozen_classifier(model)
    count, total = 0, 0.0
    for images, labels in loader:
        if (labels == target_class).any():
            raise ValueError("Targeted loss probe must exclude target-class images")
        images = images.to(device)
        patched = apply_patch(images, patch, locations=fixed_locations(len(images), location))
        targets = torch.full((len(images),), target_class, device=device, dtype=torch.long)
        loss = nn.functional.cross_entropy(model(patched), targets, reduction="sum")
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite targeted probe loss")
        total += loss.item()
        count += len(images)
    if not count:
        raise ValueError("Targeted loss probe is empty")
    return total / count


def optimize_targeted_patch(
    model, loader, patch: nn.Parameter, *, target_class: int,
    location: tuple[int, int], steps: int, learning_rate: float,
    device: torch.device | str, log_every: int = 25, on_step=None,
):
    """Minimize target CE using Adam on patch alone; project after every step.

    Inputs and the single shared patch remain in [0,1] pixel space; the model
    normalizes internally. The loader must contain only non-target training
    samples. It cycles if the budget exceeds one pass. Validation is never
    consulted. Logged loss and L2 gradient norm precede each update; pixel
    statistics follow the update and projection. There is no LR scheduler.
    Optional on_step(row, detached_patch_copy, optimizer) runs after projection;
    it may save checkpoints but must not mutate the optimizer or RNG state.
    """
    require_frozen_classifier(model)
    if not isinstance(patch, nn.Parameter) or not patch.requires_grad or patch.ndim != 3:
        raise ValueError("patch must be a learnable [3,h,w] nn.Parameter")
    if patch.shape[0] != 3 or patch.shape[1] != patch.shape[2]:
        raise ValueError("patch must have shape [3,size,size]")
    validate_attack_settings(patch.shape[1], location, target_class)
    if steps < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Positive steps and finite positive learning_rate required")
    if not torch.isfinite(patch).all() or patch.min() < 0 or patch.max() > 1:
        raise ValueError("Initial patch must be finite and in [0,1]")
    optimizer = torch.optim.Adam([patch], lr=learning_rate)
    iterator = iter(loader)
    history = []
    samples_seen = 0
    for step in range(1, steps + 1):
        try:
            images, labels = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            try:
                images, labels = next(iterator)
            except StopIteration as error:
                raise ValueError("Attack training loader is empty") from error
        if (labels == target_class).any():
            raise ValueError("Attack training loader must exclude target-class images")
        images = images.to(device)
        targets = torch.full((len(images),), target_class, device=device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        patched = apply_patch(images, patch, locations=fixed_locations(len(images), location))
        loss = nn.functional.cross_entropy(model(patched), targets)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite targeted loss at step {step}")
        loss.backward()
        if patch.grad is None or not torch.isfinite(patch.grad).all():
            raise FloatingPointError(f"Missing or non-finite patch gradient at step {step}")
        gradient_norm = torch.linalg.vector_norm(patch.grad).item()
        if not math.isfinite(gradient_norm):
            raise FloatingPointError(f"Non-finite gradient norm at step {step}")
        optimizer.step()
        with torch.no_grad():
            patch.clamp_(0, 1)
        if not torch.isfinite(patch).all():
            raise FloatingPointError(f"Non-finite patch pixels at step {step}")
        samples_seen += len(images)
        row = {
            "step": step, "targeted_loss": loss.item(), "gradient_l2": gradient_norm,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "batch_samples": len(images), "samples_seen": samples_seen,
            **patch_statistics(patch),
        }
        history.append(row)
        if on_step is not None:
            on_step(row.copy(), patch.detach().clone(), optimizer)
        if log_every and (step == 1 or step % log_every == 0 or step == steps):
            print(f"step={step}/{steps} target_loss={loss.item():.6f} "
                  f"gradient_l2={gradient_norm:.6f} "
                  f"range=[{row['patch_min']:.4f},{row['patch_max']:.4f}]", flush=True)
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError("Frozen classifier unexpectedly accumulated gradients")
    return history
