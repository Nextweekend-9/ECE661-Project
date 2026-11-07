"""Patch placement strategies for the placement-robustness extension.

Every strategy returns an integer tensor of shape [B, 2] holding zero-based
(top, left) coordinates, matching the `locations` argument of
`attacks.patch.apply_patch`. Coordinates are always constrained so the whole
patch lands inside the image.

The extension compares patches trained at a fixed position against patches
trained at random positions, evaluating both at matched and unseen positions.
Random placement is driven by an explicit `torch.Generator` so a run can be
reproduced exactly from a recorded seed.
"""

from __future__ import annotations

from typing import Optional

import torch


def valid_range(image_size: int, patch_size: int) -> int:
    """Number of valid top (or left) offsets along one axis.

    A patch of size `patch_size` fits at offsets 0 .. image_size - patch_size
    inclusive, so there are image_size - patch_size + 1 valid positions.
    """
    if image_size <= 0 or patch_size <= 0:
        raise ValueError("image_size and patch_size must be positive")
    if patch_size > image_size:
        raise ValueError("patch_size must not exceed image_size")
    return image_size - patch_size + 1


def fixed_placement(
    batch_size: int, image_size: int, patch_size: int, *, top: int, left: int,
) -> torch.Tensor:
    """Place every patch at the same (top, left) coordinate."""
    if batch_size < 0:
        raise ValueError("batch_size must be non-negative")
    limit = valid_range(image_size, patch_size)
    if not (0 <= top < limit and 0 <= left < limit):
        raise ValueError(
            f"(top, left) must lie in [0, {limit - 1}] for a {patch_size}x{patch_size} "
            f"patch on a {image_size}x{image_size} image"
        )
    return torch.tensor([[top, left]], dtype=torch.long).repeat(batch_size, 1)


def corner_placement(batch_size: int, image_size: int, patch_size: int) -> torch.Tensor:
    """Place every patch in the top-left corner.

    This is the conventional fixed-placement baseline: it is unambiguous
    across patch sizes and never overlaps the image centre, where CIFAR-10
    objects usually sit.
    """
    return fixed_placement(batch_size, image_size, patch_size, top=0, left=0)


def center_placement(batch_size: int, image_size: int, patch_size: int) -> torch.Tensor:
    """Place every patch as close to the image centre as integer offsets allow."""
    offset = (image_size - patch_size) // 2
    return fixed_placement(batch_size, image_size, patch_size, top=offset, left=offset)


def random_placement(
    batch_size: int,
    image_size: int,
    patch_size: int,
    *,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample an independent uniform placement for each image in the batch.

    Pass a seeded `torch.Generator` to make a run reproducible; without one
    the global RNG is used and the placement is not reproducible.
    """
    if batch_size < 0:
        raise ValueError("batch_size must be non-negative")
    limit = valid_range(image_size, patch_size)
    return torch.randint(0, limit, (batch_size, 2), dtype=torch.long, generator=generator)


def all_placements(image_size: int, patch_size: int) -> torch.Tensor:
    """Every valid placement, row-major, as a [limit ** 2, 2] tensor.

    Useful for exhaustively measuring how ASR varies with position on 32x32
    images, where the position count stays small.
    """
    limit = valid_range(image_size, patch_size)
    tops = torch.arange(limit, dtype=torch.long)
    lefts = torch.arange(limit, dtype=torch.long)
    grid_tops, grid_lefts = torch.meshgrid(tops, lefts, indexing="ij")
    return torch.stack([grid_tops.reshape(-1), grid_lefts.reshape(-1)], dim=1)
