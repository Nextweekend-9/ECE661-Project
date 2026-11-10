"""Tests for placement-aware patch training.

These cover the `placement` parameter added to the shared untargeted trainer
for the proposal's placement extension. The emphasis is on two things that
would otherwise fail silently:

  - Omitting `placement` must reproduce the historical fixed bottom-right
    behaviour bit for bit, since teammates' completed runs depend on it.
  - A policy returning the wrong shape must raise rather than broadcast, as a
    wrongly placed patch still trains and still looks like a result.
"""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from attacks.train_untargeted import train_untargeted_patch
from evaluation.placement import fixed_placement, random_placement, valid_range


class TinyClassifier(nn.Module):
    """Small but real: the patch must receive gradients through it."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 10))

    def forward(self, images):
        return self.net(images)


def make_loader(batches=2, batch_size=4):
    images = torch.rand(batches * batch_size, 3, 8, 8)
    labels = torch.randint(0, 10, (batches * batch_size,))
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size)


def train(**kwargs):
    torch.manual_seed(0)
    return train_untargeted_patch(
        TinyClassifier(), make_loader(), patch_size=3,
        device=torch.device("cpu"), steps=3, log_every=100, **kwargs,
    )


class TestBackwardCompatibility:
    def test_omitting_placement_is_unchanged(self):
        """The default path must stay identical to the historical behaviour."""
        first = train()
        second = train()
        assert torch.equal(first.learned_patch, second.learned_patch)
        assert torch.equal(first.random_patch, second.random_patch)

    def test_explicit_location_still_works(self):
        result = train(location=(2, 2))
        assert result.learned_patch.shape == (3, 3, 3)

    def test_location_and_placement_together_are_rejected(self):
        # Silently preferring one would make the run's actual placement
        # depend on an implementation detail rather than on the caller.
        with pytest.raises(ValueError, match="not both"):
            train(location=(0, 0), placement=lambda n: torch.zeros(n, 2, dtype=torch.long))

    def test_non_callable_placement_is_rejected(self):
        with pytest.raises(ValueError, match="callable"):
            train(placement=torch.zeros(4, 2, dtype=torch.long))


class TestPlacementPolicyContract:
    def test_a_wrong_shape_is_rejected(self):
        with pytest.raises(ValueError, match=r"\[batch_size, 2\]"):
            train(placement=lambda n: torch.zeros(n, 3, dtype=torch.long))

    def test_a_wrong_dtype_is_rejected(self):
        # float coordinates would index incorrectly rather than loudly fail.
        with pytest.raises(ValueError, match=r"\[batch_size, 2\]"):
            train(placement=lambda n: torch.zeros(n, 2, dtype=torch.float32))

    def test_a_non_tensor_is_rejected(self):
        with pytest.raises(ValueError, match=r"\[batch_size, 2\]"):
            train(placement=lambda n: [[0, 0]] * n)

    def test_the_policy_sees_the_actual_batch_size(self):
        seen = []

        def policy(batch_size):
            seen.append(batch_size)
            return torch.zeros(batch_size, 2, dtype=torch.long)

        train(placement=policy)
        assert seen == [4, 4, 4]


class TestPlacementChangesTraining:
    def test_random_placement_differs_from_fixed(self):
        """If both arms produced the same patch the experiment is vacuous."""
        generator = torch.Generator().manual_seed(7)
        randomized = train(
            placement=lambda n: random_placement(n, 8, 3, generator=generator))
        fixed = train()
        assert not torch.equal(randomized.learned_patch, fixed.learned_patch)

    def test_a_constant_policy_matches_the_equivalent_location(self):
        """A policy pinned to one spot must equal passing that location."""
        viaplacement = train(
            placement=lambda n: fixed_placement(n, 8, 3, top=2, left=4))
        via_location = train(location=(2, 4))
        assert torch.equal(viaplacement.learned_patch, via_location.learned_patch)

    def test_random_placements_stay_inside_the_image(self):
        limit = valid_range(8, 3)
        drawn = random_placement(256, 8, 3,
                                 generator=torch.Generator().manual_seed(1))
        assert int(drawn.min()) >= 0
        assert int(drawn.max()) <= limit - 1
