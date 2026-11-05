"""Explicit-denominator targeted ASR with a paired random-patch control."""

from dataclasses import dataclass

import torch

from attacks.patch import apply_patch
from attacks.targeted import fixed_locations, require_frozen_classifier


@dataclass(frozen=True)
class TargetedASR:
    numerator: int
    denominator: int

    @property
    def asr(self) -> float | None:
        return self.numerator / self.denominator if self.denominator else None


def targeted_asr(clean_predictions, patched_predictions, labels, *, target_class):
    """P(patched predicts target | clean correct and true label != target).

    All arguments are one-dimensional class-index tensors with identical shape.
    An empty eligible set gives asr=None, never a misleading zero success rate.
    """
    if not 0 <= target_class <= 9:
        raise ValueError("target_class must be in [0,9]")
    if (labels.ndim != 1 or clean_predictions.shape != labels.shape
            or patched_predictions.shape != labels.shape):
        raise ValueError("Predictions and labels must have the same one-dimensional shape")
    eligible = (clean_predictions == labels) & (labels != target_class)
    successes = eligible & (patched_predictions == target_class)
    return TargetedASR(int(successes.sum().item()), int(eligible.sum().item()))


@torch.no_grad()
def evaluate_targeted(model, loader, patch, random_patch, *, target_class, location, device):
    """Evaluate both patches on the SAME held-out loader and clean eligibility.

    Sequential sample_index values refer to loader order; the pilot supplies a
    non-shuffled validation loader. Predictions on ineligible rows are retained
    for auditing but are excluded from both ASR denominators.
    """
    require_frozen_classifier(model)
    records = []
    clean_all, patched_all, random_all, labels_all = [], [], [], []
    for images, labels in loader:
        images = images.to(device)
        locations = fixed_locations(len(images), location)
        clean_logits = model(images)
        patched_logits = model(apply_patch(images, patch, locations=locations))
        random_logits = model(apply_patch(images, random_patch, locations=locations))
        if not all(torch.isfinite(logits).all() for logits in (clean_logits, patched_logits, random_logits)):
            raise FloatingPointError("Non-finite evaluation logits")
        predictions = [logits.argmax(1).cpu() for logits in (clean_logits, patched_logits, random_logits)]
        target_probs = [logits.softmax(1)[:, target_class].cpu() for logits in
                        (clean_logits, patched_logits, random_logits)]
        labels = labels.cpu()
        clean_all.append(predictions[0])
        patched_all.append(predictions[1])
        random_all.append(predictions[2])
        labels_all.append(labels)
        for index in range(len(labels)):
            truth, clean, learned, control = [int(tensor[index]) for tensor in [labels, *predictions]]
            eligible = clean == truth and truth != target_class
            records.append({
                "sample_index": len(records), "true_label": truth, "clean_prediction": clean,
                "patched_prediction": learned, "random_prediction": control,
                "eligible": eligible, "targeted_success": eligible and learned == target_class,
                "random_success": eligible and control == target_class,
                "clean_target_probability": float(target_probs[0][index]),
                "patched_target_probability": float(target_probs[1][index]),
                "random_target_probability": float(target_probs[2][index]),
            })
    if not labels_all:
        raise ValueError("Validation loader is empty")
    labels, clean, learned, random = [torch.cat(values) for values in
                                    (labels_all, clean_all, patched_all, random_all)]
    return {
        "clean_correct": int((clean == labels).sum()), "total_samples": len(labels),
        "clean_accuracy": float((clean == labels).double().mean()),
        "learned": targeted_asr(clean, learned, labels, target_class=target_class),
        "random": targeted_asr(clean, random, labels, target_class=target_class),
    }, records
