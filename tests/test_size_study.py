"""Control checks for bottom-right placement and reuse of the 7x7 snapshot."""

import copy

import pytest
import torch

from attacks.patch import apply_patch
from scripts.targeted_size_study import bottom_right_location, verify_reusable_checkpoint


@pytest.mark.parametrize("size,expected", [(3, (29, 29)), (5, (27, 27)), (7, (25, 25)), (16, (16, 16))])
def test_each_patch_ends_at_bottom_right_without_changing_uncovered_pixels(size, expected):
    location = bottom_right_location(size)
    assert location == expected
    result = apply_patch(torch.zeros(1, 3, 32, 32), torch.ones(3, size, size),
                         locations=torch.tensor([location]))
    assert result.sum().item() == 3 * size * size
    assert torch.equal(result[0, :, 32-size:, 32-size:], torch.ones(3, size, size))
    assert result[0, :, :32-size, :].sum() == 0
    assert result[0, :, :, :32-size].sum() == 0


def reusable_snapshot():
    return {
        "step": 500, "patch": torch.full((3, 7, 7), 0.5),
        "random_patch": torch.rand(3, 7, 7, generator=torch.Generator().manual_seed(42)),
        "classifier_state_sha256": "model", "source_checkpoint_sha256": "checkpoint",
        "config": {"target_class": 0, "patch_size": 7, "top": 25, "left": 25,
                   "learning_rate": 0.05, "batch_size": 128, "seed": 42,
                   "probe_size": 1024, "steps": 2000},
        "optimizer_state": {"param_groups": [{"lr": 0.05}], "state": {0: {"step": torch.tensor(500.)}}},
    }


def test_reuse_checks_snapshot_step_instead_of_source_total_budget():
    verify_reusable_checkpoint(reusable_snapshot(), "model", "checkpoint")


@pytest.mark.parametrize("key,value", [("learning_rate", 0.1), ("seed", 43), ("target_class", 1), ("top", 24)])
def test_reuse_refuses_changed_controlled_configuration(key, value):
    snapshot = copy.deepcopy(reusable_snapshot())
    snapshot["config"][key] = value
    with pytest.raises(ValueError, match="configuration differs"):
        verify_reusable_checkpoint(snapshot, "model", "checkpoint")
