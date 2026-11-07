"""CPU tests for patch placement strategies."""

import pytest
import torch

from evaluation.placement import (
    all_placements,
    center_placement,
    corner_placement,
    fixed_placement,
    random_placement,
    valid_range,
)

PATCH_SIZES = [3, 5, 7, 16]


def assert_within_bounds(locations, image_size, patch_size):
    assert locations.dtype == torch.long
    assert locations.shape[1] == 2
    assert (locations >= 0).all()
    assert (locations + patch_size <= image_size).all()


class TestValidRange:
    @pytest.mark.parametrize("patch_size", PATCH_SIZES)
    def test_counts_inclusive_offsets(self, patch_size):
        assert valid_range(32, patch_size) == 32 - patch_size + 1

    def test_patch_filling_the_image_has_one_position(self):
        assert valid_range(32, 32) == 1

    @pytest.mark.parametrize("image_size,patch_size", [(32, 33), (0, 1), (32, 0), (-1, 1)])
    def test_rejects_invalid_sizes(self, image_size, patch_size):
        with pytest.raises(ValueError):
            valid_range(image_size, patch_size)


class TestFixedPlacement:
    @pytest.mark.parametrize("patch_size", PATCH_SIZES)
    def test_every_image_gets_the_same_location(self, patch_size):
        locations = fixed_placement(8, 32, patch_size, top=2, left=3)
        assert locations.shape == (8, 2)
        assert (locations == torch.tensor([2, 3])).all()
        assert_within_bounds(locations, 32, patch_size)

    @pytest.mark.parametrize("patch_size", PATCH_SIZES)
    def test_corner_is_the_origin(self, patch_size):
        locations = corner_placement(4, 32, patch_size)
        assert (locations == 0).all()
        assert_within_bounds(locations, 32, patch_size)

    @pytest.mark.parametrize("patch_size", PATCH_SIZES)
    def test_center_is_within_bounds_and_centered(self, patch_size):
        locations = center_placement(4, 32, patch_size)
        expected = (32 - patch_size) // 2
        assert (locations == expected).all()
        assert_within_bounds(locations, 32, patch_size)

    def test_rejects_out_of_bounds_coordinates(self):
        with pytest.raises(ValueError, match="must lie in"):
            fixed_placement(4, 32, 16, top=17, left=0)
        with pytest.raises(ValueError, match="must lie in"):
            fixed_placement(4, 32, 16, top=0, left=-1)

    def test_largest_valid_offset_is_accepted(self):
        locations = fixed_placement(2, 32, 16, top=16, left=16)
        assert_within_bounds(locations, 32, 16)

    def test_empty_batch_is_allowed(self):
        assert fixed_placement(0, 32, 3, top=0, left=0).shape == (0, 2)


class TestRandomPlacement:
    @pytest.mark.parametrize("patch_size", PATCH_SIZES)
    def test_always_within_bounds(self, patch_size):
        generator = torch.Generator().manual_seed(0)
        locations = random_placement(512, 32, patch_size, generator=generator)
        assert locations.shape == (512, 2)
        assert_within_bounds(locations, 32, patch_size)

    def test_same_seed_reproduces_the_same_placements(self):
        first = random_placement(32, 32, 5, generator=torch.Generator().manual_seed(7))
        second = random_placement(32, 32, 5, generator=torch.Generator().manual_seed(7))
        assert torch.equal(first, second)

    def test_different_seeds_differ(self):
        first = random_placement(64, 32, 5, generator=torch.Generator().manual_seed(1))
        second = random_placement(64, 32, 5, generator=torch.Generator().manual_seed(2))
        assert not torch.equal(first, second)

    def test_placements_actually_vary_within_a_batch(self):
        generator = torch.Generator().manual_seed(0)
        locations = random_placement(256, 32, 3, generator=generator)
        assert locations.unique(dim=0).shape[0] > 1

    def test_patch_filling_the_image_has_only_the_origin(self):
        generator = torch.Generator().manual_seed(0)
        locations = random_placement(16, 32, 32, generator=generator)
        assert (locations == 0).all()


class TestAllPlacements:
    @pytest.mark.parametrize("patch_size", PATCH_SIZES)
    def test_enumerates_every_position_exactly_once(self, patch_size):
        locations = all_placements(32, patch_size)
        limit = valid_range(32, patch_size)
        assert locations.shape == (limit * limit, 2)
        assert locations.unique(dim=0).shape[0] == limit * limit
        assert_within_bounds(locations, 32, patch_size)

    def test_includes_both_extreme_corners(self):
        locations = all_placements(32, 16).tolist()
        assert [0, 0] in locations
        assert [16, 16] in locations
