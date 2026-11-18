"""Shared clean-accuracy and attack-success-rate definitions.

These implement the evaluation protocol fixed in the project proposal:

  Clean accuracy  -- over all evaluated images.
  Untargeted ASR  -- denominator is images the evaluated model classifies
                     correctly when unpatched; a success is any patched
                     prediction that differs from the true label.
  Targeted ASR    -- denominator is clean-correct images whose true label
                     differs from the target class; a success is a patched
                     prediction equal to the target.
  Transfer ASR    -- the same two definitions, conditioned on the clean
                     correctness of the model being evaluated (not the model
                     the patch was optimized against). Use
                     `common_clean_correct` when comparing across models on a
                     shared subset.

Every result carries its own numerator and denominator so counts can be
reported explicitly, as the proposal requires. Functions here operate on
precomputed prediction tensors and never touch a model, so a single forward
pass can feed many metrics and cross-model comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch


@dataclass(frozen=True)
class Rate:
    """A metric reported as an explicit numerator over a denominator."""

    successes: int
    total: int

    def __post_init__(self):
        if self.total < 0 or self.successes < 0:
            raise ValueError("successes and total must be non-negative")
        if self.successes > self.total:
            raise ValueError("successes cannot exceed total")

    @property
    def rate(self) -> Optional[float]:
        """The rate, or None when the denominator is empty.

        An empty denominator is reported as None rather than 0.0 so that
        "no eligible images" is never silently read as "the attack failed".
        """
        return self.successes / self.total if self.total else None

    def __str__(self) -> str:
        if self.total == 0:
            return "n/a (0 eligible images)"
        return f"{self.rate:.4f} ({self.successes}/{self.total})"


@dataclass(frozen=True)
class PredictionRecord:
    """Clean and patched predictions for one model over one image set.

    All three tensors are 1-D, equal length, and aligned image-by-image.
    """

    labels: torch.Tensor
    clean_predictions: torch.Tensor
    patched_predictions: Optional[torch.Tensor] = None

    def __post_init__(self):
        tensors = {"labels": self.labels, "clean_predictions": self.clean_predictions}
        if self.patched_predictions is not None:
            tensors["patched_predictions"] = self.patched_predictions

        for name, tensor in tensors.items():
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
            if tensor.ndim != 1:
                raise ValueError(f"{name} must be 1-D")
            if tensor.is_floating_point() or tensor.dtype == torch.bool:
                raise TypeError(f"{name} must have an integer dtype")

        lengths = {tensor.numel() for tensor in tensors.values()}
        if len(lengths) > 1:
            raise ValueError("labels and predictions must have equal length")

    def __len__(self) -> int:
        return self.labels.numel()

    def require_patched(self) -> torch.Tensor:
        if self.patched_predictions is None:
            raise ValueError("this record holds no patched predictions")
        return self.patched_predictions

    def clean_correct(self) -> torch.Tensor:
        """Boolean mask of images classified correctly without a patch."""
        return self.clean_predictions == self.labels


def _resolve_subset(record: PredictionRecord, subset: Optional[torch.Tensor]) -> torch.Tensor:
    """Combine a record's own length with an optional boolean subset mask."""
    if subset is None:
        return torch.ones(len(record), dtype=torch.bool)
    if not isinstance(subset, torch.Tensor):
        raise TypeError("subset must be a torch.Tensor")
    if subset.dtype != torch.bool:
        raise TypeError("subset must be a boolean mask")
    if subset.shape != record.labels.shape:
        raise ValueError("subset must have the same length as the record")
    return subset


def clean_accuracy(record: PredictionRecord, subset: Optional[torch.Tensor] = None) -> Rate:
    """Accuracy on unpatched images, over every image in the subset."""
    mask = _resolve_subset(record, subset)
    return Rate(int((record.clean_correct() & mask).sum()), int(mask.sum()))


def untargeted_asr(record: PredictionRecord, subset: Optional[torch.Tensor] = None) -> Rate:
    """Untargeted ASR over clean-correct images.

    A success is a patched prediction that differs from the true label.
    """
    eligible = record.clean_correct() & _resolve_subset(record, subset)
    successes = (record.require_patched() != record.labels) & eligible
    return Rate(int(successes.sum()), int(eligible.sum()))


def targeted_asr(
    record: PredictionRecord, target_class: int, subset: Optional[torch.Tensor] = None,
) -> Rate:
    """Targeted ASR over clean-correct images whose true label is not the target.

    Images already labelled as the target class are excluded, since a patched
    prediction of the target would otherwise count as a success for an image
    the model was supposed to classify that way anyway.
    """
    eligible = (
        record.clean_correct()
        & (record.labels != target_class)
        & _resolve_subset(record, subset)
    )
    successes = (record.require_patched() == target_class) & eligible
    return Rate(int(successes.sum()), int(eligible.sum()))


def common_clean_correct(records: Sequence[PredictionRecord]) -> torch.Tensor:
    """Mask of images every given model classifies correctly when unpatched.

    Use this for cross-model transfer tables so each architecture is scored on
    an identical image subset. Records must be aligned image-by-image, i.e.
    produced from the same dataset in the same order.
    """
    if not records:
        raise ValueError("records must not be empty")

    lengths = {len(record) for record in records}
    if len(lengths) > 1:
        raise ValueError("records must all have the same length")

    labels = records[0].labels
    for record in records[1:]:
        if not torch.equal(record.labels, labels):
            raise ValueError("records must share identical labels in the same order")

    mask = records[0].clean_correct()
    for record in records[1:]:
        mask = mask & record.clean_correct()
    return mask
