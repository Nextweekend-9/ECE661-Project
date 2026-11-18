"""CPU tests for prediction collection, using stub models and data.

These avoid real CIFAR-10 and real classifiers so the evaluation interface
stays testable offline. Patched-prediction paths additionally depend on
attacks.patch.apply_patch, which is not yet on this branch, so they skip
cleanly until that merges.
"""

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from evaluation.evaluator import collect_predictions
from evaluation.metrics import clean_accuracy
from evaluation.placement import corner_placement

DEVICE = torch.device("cpu")


class ConstantModel(torch.nn.Module):
    """Predicts a fixed class, with a parameter so eval/train state is real."""

    def __init__(self, predicted_class: int, num_classes: int = 10):
        super().__init__()
        self.predicted_class = predicted_class
        self.num_classes = num_classes
        self.unused = torch.nn.Parameter(torch.zeros(1))

    def forward(self, images):
        logits = torch.zeros(images.shape[0], self.num_classes)
        logits[:, self.predicted_class] = 1.0
        return logits


class BrightnessModel(torch.nn.Module):
    """Predicts class 1 for bright images and class 0 for dark ones.

    Lets a patch visibly change predictions without needing a trained model.
    """

    def __init__(self, threshold: float = 0.5):
        super().__init__()
        self.threshold = threshold
        self.unused = torch.nn.Parameter(torch.zeros(1))

    def forward(self, images):
        bright = images.mean(dim=(1, 2, 3)) > self.threshold
        logits = torch.zeros(images.shape[0], 10)
        logits[torch.arange(images.shape[0]), bright.long()] = 1.0
        return logits


def make_loader(images, labels, batch_size=2):
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size, shuffle=False)


def test_collects_clean_predictions_in_dataset_order():
    images = torch.zeros(6, 3, 8, 8)
    labels = torch.tensor([3, 3, 1, 3, 0, 3])
    record = collect_predictions(ConstantModel(3), make_loader(images, labels), device=DEVICE)

    assert len(record) == 6
    assert torch.equal(record.labels, labels)
    assert (record.clean_predictions == 3).all()
    assert record.patched_predictions is None
    assert clean_accuracy(record).successes == 4


def test_batching_does_not_change_results():
    images = torch.rand(7, 3, 8, 8)
    labels = torch.zeros(7, dtype=torch.long)
    model = BrightnessModel()

    one = collect_predictions(model, make_loader(images, labels, 1), device=DEVICE)
    many = collect_predictions(model, make_loader(images, labels, 4), device=DEVICE)
    assert torch.equal(one.clean_predictions, many.clean_predictions)


def test_model_training_state_is_restored():
    model = ConstantModel(0)
    model.train()
    collect_predictions(model, make_loader(torch.zeros(2, 3, 8, 8), torch.zeros(2, dtype=torch.long)), device=DEVICE)
    assert model.training

    model.eval()
    collect_predictions(model, make_loader(torch.zeros(2, 3, 8, 8), torch.zeros(2, dtype=torch.long)), device=DEVICE)
    assert not model.training


def test_patch_without_placement_is_rejected():
    with pytest.raises(ValueError, match="placement"):
        collect_predictions(
            ConstantModel(0),
            make_loader(torch.zeros(2, 3, 8, 8), torch.zeros(2, dtype=torch.long)),
            device=DEVICE,
            patch=torch.ones(3, 2, 2),
        )


def test_collect_predictions_does_not_track_gradients():
    images = torch.rand(4, 3, 8, 8, requires_grad=True)
    labels = torch.zeros(4, dtype=torch.long)
    record = collect_predictions(BrightnessModel(), make_loader(images.detach(), labels), device=DEVICE)
    assert not record.clean_predictions.requires_grad


class TestPatchedPredictions:
    """Requires the shared apply_patch, which has not merged into this branch."""

    @pytest.fixture(autouse=True)
    def require_apply_patch(self):
        pytest.importorskip("attacks.patch", reason="attacks.patch.apply_patch not on this branch yet")

    def test_patch_changes_predictions(self):
        images = torch.zeros(4, 3, 8, 8)  # dark -> class 0
        labels = torch.zeros(4, dtype=torch.long)
        record = collect_predictions(
            BrightnessModel(),
            make_loader(images, labels),
            device=DEVICE,
            patch=torch.ones(3, 8, 8),  # fully covers -> bright -> class 1
            placement=lambda n: corner_placement(n, 8, 8),
        )
        assert (record.clean_predictions == 0).all()
        assert (record.patched_predictions == 1).all()

    def test_clean_predictions_are_unaffected_by_the_patch(self):
        images = torch.zeros(4, 3, 8, 8)
        labels = torch.zeros(4, dtype=torch.long)
        model = BrightnessModel()

        without = collect_predictions(model, make_loader(images, labels), device=DEVICE)
        with_patch = collect_predictions(
            model, make_loader(images, labels), device=DEVICE,
            patch=torch.ones(3, 8, 8), placement=lambda n: corner_placement(n, 8, 8),
        )
        assert torch.equal(without.clean_predictions, with_patch.clean_predictions)
