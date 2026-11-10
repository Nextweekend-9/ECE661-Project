"""Minimal training loop for one universal untargeted pixel-space patch."""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from attacks.untargeted import optimize_untargeted_step


@dataclass
class PatchTrainingResult:
    """Final patch, untouched random control, and per-step measurements."""

    learned_patch: torch.Tensor
    random_patch: torch.Tensor
    history: list[dict[str, int | float]]


def train_untargeted_patch(
    classifier: nn.Module,
    loader: DataLoader,
    *,
    patch_size: int,
    device: torch.device | str,
    location: tuple[int, int] | None = None,
    placement: Callable[[int], torch.Tensor] | None = None,
    steps: int = 500,
    learning_rate: float = 0.05,
    seed: int = 42,
    log_every: int = 50,
) -> PatchTrainingResult:
    """Maximize true-label CE using one patch shared across all training batches.

    Images and patch values use unnormalized RGB pixels in [0, 1]. When no
    location is supplied, the patch occupies the bottom-right image corner.
    The loader is cycled until exactly ``steps`` updates have completed.
    ``elapsed_seconds`` in history is cumulative wall time since the first step.

    ``placement`` makes the position vary during training, which is what the
    proposal's placement extension compares against fixed-position training.
    It is called once per step with the batch size and must return a long
    tensor of shape [B, 2] holding zero-based (top, left) coordinates; the
    policy itself, including its random seeding, belongs to the caller so that
    this loop stays agnostic to it. Supplying both ``location`` and
    ``placement`` is rejected rather than silently resolved, because the two
    express contradictory intents. Omitting both keeps the historical
    bottom-right behaviour exactly, so existing callers are unaffected.
    """
    if type(patch_size) is not int or patch_size <= 0:
        raise ValueError("patch_size must be a positive integer")
    if type(steps) is not int or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if not isinstance(learning_rate, (int, float)) or not 0 < learning_rate < float("inf"):
        raise ValueError("learning_rate must be finite and positive")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(log_every) is not int or log_every <= 0:
        raise ValueError("log_every must be a positive integer")
    if location is not None and (
        not isinstance(location, tuple)
        or len(location) != 2
        or any(type(coordinate) is not int for coordinate in location)
    ):
        raise ValueError("location must be an integer (top, left) tuple")
    if placement is not None:
        if location is not None:
            raise ValueError("pass either location or placement, not both")
        if not callable(placement):
            raise ValueError("placement must be callable")

    generator = torch.Generator().manual_seed(seed)
    initial_patch = torch.rand(3, patch_size, patch_size, generator=generator).to(device)
    random_patch = initial_patch.clone()
    patch = nn.Parameter(initial_patch)
    optimizer = torch.optim.Adam([patch], lr=learning_rate)
    history: list[dict[str, int | float]] = []
    iterator = iter(loader)
    processed = 0
    start = perf_counter()

    for step in range(1, steps + 1):
        try:
            images, labels = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            try:
                images, labels = next(iterator)
            except StopIteration as exc:
                raise ValueError("Cannot train on an empty loader") from exc

        images = images.to(device)
        labels = labels.to(device)
        if placement is not None:
            locations = placement(len(images))
            # Validated every step rather than once: a policy that returns the
            # wrong shape would otherwise be broadcast into silently wrong
            # placements, and the resulting patch would look trained.
            if (
                not isinstance(locations, torch.Tensor)
                or locations.shape != (len(images), 2)
                or locations.dtype != torch.long
            ):
                raise ValueError(
                    "placement must return a long tensor of shape [batch_size, 2]"
                )
        else:
            top, left = location if location is not None else (
                images.shape[-2] - patch_size,
                images.shape[-1] - patch_size,
            )
            locations = (
                torch.tensor((top, left), dtype=torch.long).view(1, 2).expand(len(images), 2)
            )
        metrics = optimize_untargeted_step(
            classifier, patch, images, labels, locations=locations, optimizer=optimizer
        )
        processed += metrics["num_samples"]
        elapsed = perf_counter() - start
        record: dict[str, int | float] = {
            "step": step,
            "loss": metrics["loss"],
            "patch_grad_norm": patch.grad.detach().norm().item(),
            "patch_min": patch.detach().min().item(),
            "patch_mean": patch.detach().mean().item(),
            "patch_max": patch.detach().max().item(),
            "elapsed_seconds": elapsed,
        }
        history.append(record)
        if step == 1 or step % log_every == 0 or step == steps:
            images_per_second = processed / elapsed if elapsed else 0.0
            eta = elapsed / step * (steps - step)
            print(
                f"Patch step {step}/{steps} | loss {record['loss']:.4f} | "
                f"{images_per_second:.1f} images/s | ETA {eta:.1f}s",
                flush=True,
            )

    return PatchTrainingResult(patch.detach().clone(), random_patch, history)
