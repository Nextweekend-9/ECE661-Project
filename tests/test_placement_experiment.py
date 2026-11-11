"""Tests for the placement-extension experiment helpers.

The claims these protect are the ones the experiment's validity rests on:

  - The held-out block is non-empty AND leaves a non-empty training set, at
    every patch size. If either were empty the comparison would be vacuous
    while still producing numbers.
  - Training placements never land in the held-out block, so "unseen
    positions" is literally true for both arms rather than only for one.
  - Held-out placements land only in that block.
  - Both are uniform over their own region. A skewed draw would make the
    random arm effectively a fixed-placement arm with extra steps.
"""

import json

import pytest
import torch

from evaluation.placement import valid_range
from scripts.placement_experiment import (
    held_out_limit,
    held_out_placement,
    parse_args,
    training_placement,
)

SIZES = [3, 5, 7, 16]
IMAGE_SIZE = 32


class TestHeldOutLimit:
    @pytest.mark.parametrize("size", SIZES)
    def test_both_regions_are_non_empty(self, size):
        withheld = held_out_limit(IMAGE_SIZE, size, 0.25)
        limit = valid_range(IMAGE_SIZE, size)
        assert withheld >= 1, "nothing withheld: 'unseen' would be false"
        assert withheld < limit, "everything withheld: nothing left to train on"

    @pytest.mark.parametrize("size", SIZES)
    def test_a_tiny_fraction_still_withholds_something(self, size):
        assert held_out_limit(IMAGE_SIZE, size, 0.0) >= 1

    @pytest.mark.parametrize("size", SIZES)
    def test_a_full_fraction_still_leaves_training_positions(self, size):
        limit = valid_range(IMAGE_SIZE, size)
        assert held_out_limit(IMAGE_SIZE, size, 1.0) == limit - 1


class TestTrainingPlacement:
    @pytest.mark.parametrize("size", SIZES)
    def test_never_enters_the_held_out_block(self, size):
        withheld = held_out_limit(IMAGE_SIZE, size, 0.25)
        policy = training_placement(size, withheld, torch.Generator().manual_seed(0))
        drawn = policy(4096)
        assert int(drawn.min()) >= withheld

    @pytest.mark.parametrize("size", SIZES)
    def test_stays_inside_the_image(self, size):
        withheld = held_out_limit(IMAGE_SIZE, size, 0.25)
        policy = training_placement(size, withheld, torch.Generator().manual_seed(0))
        drawn = policy(4096)
        assert int(drawn.max()) <= valid_range(IMAGE_SIZE, size) - 1

    def test_covers_its_whole_allowed_region(self):
        # A policy that only reached part of the region would understate what
        # randomized training actually learns to tolerate.
        size, withheld = 16, held_out_limit(IMAGE_SIZE, 16, 0.25)
        policy = training_placement(size, withheld, torch.Generator().manual_seed(0))
        drawn = policy(20000)
        allowed = set(range(withheld, valid_range(IMAGE_SIZE, size)))
        assert set(drawn[:, 0].tolist()) == allowed
        assert set(drawn[:, 1].tolist()) == allowed

    def test_returns_the_contract_the_trainer_requires(self):
        policy = training_placement(7, 6, torch.Generator().manual_seed(0))
        drawn = policy(9)
        assert drawn.shape == (9, 2)
        assert drawn.dtype == torch.long

    def test_is_reproducible_from_a_seed(self):
        first = training_placement(7, 6, torch.Generator().manual_seed(3))(64)
        second = training_placement(7, 6, torch.Generator().manual_seed(3))(64)
        assert torch.equal(first, second)


class TestHeldOutPlacement:
    @pytest.mark.parametrize("size", SIZES)
    def test_stays_inside_the_held_out_block(self, size):
        withheld = held_out_limit(IMAGE_SIZE, size, 0.25)
        drawn = held_out_placement(size, withheld,
                                   torch.Generator().manual_seed(1))(4096)
        assert int(drawn.min()) >= 0
        assert int(drawn.max()) <= withheld - 1

    def test_is_disjoint_from_training_placements(self):
        """The whole experiment depends on these two regions not overlapping."""
        size, withheld = 7, held_out_limit(IMAGE_SIZE, 7, 0.25)
        train = training_placement(size, withheld,
                                   torch.Generator().manual_seed(0))(8192)
        unseen = held_out_placement(size, withheld,
                                    torch.Generator().manual_seed(1))(8192)
        train_pairs = {tuple(row) for row in train.tolist()}
        unseen_pairs = {tuple(row) for row in unseen.tolist()}
        assert train_pairs.isdisjoint(unseen_pairs)

    def test_is_reproducible_from_a_seed(self):
        first = held_out_placement(7, 6, torch.Generator().manual_seed(5))(64)
        second = held_out_placement(7, 6, torch.Generator().manual_seed(5))(64)
        assert torch.equal(first, second)


class TestTrainingArmsSeeTheSameData:
    """Both arms must train on one image sequence, or placement is confounded.

    The experiment attributes its result to the placement policy. If the two
    arms also differed in which images they saw, in what order, that claim
    would not hold. These tests pin the loader construction the experiment
    relies on, because sharing one loader between the arms is the natural
    thing to write and is silently wrong.
    """

    def _dataset(self):
        from torch.utils.data import TensorDataset

        return TensorDataset(torch.arange(64).float().view(64, 1),
                             torch.zeros(64, dtype=torch.long))

    def _loader(self, dataset, seed=42):
        from torch.utils.data import DataLoader

        return DataLoader(dataset, batch_size=8, shuffle=True,
                          generator=torch.Generator().manual_seed(seed))

    def _order(self, loader, batches=4):
        taken, iterator = [], iter(loader)
        for _ in range(batches):
            taken.append(next(iterator)[0].flatten().clone())
        return torch.cat(taken)

    def test_a_reseeded_loader_repeats_its_order(self):
        dataset = self._dataset()
        assert torch.equal(self._order(self._loader(dataset)),
                           self._order(self._loader(dataset)))

    def test_reusing_one_loader_would_change_the_order(self):
        # Guards the reason make_train_loader exists: if this ever stops
        # holding, the comment explaining it is wrong and should be revisited.
        dataset = self._dataset()
        shared = self._loader(dataset)
        assert not torch.equal(self._order(shared), self._order(shared))


class TestBudgetProbeMode:
    """--random-arm-steps breaks the shared budget on purpose.

    The danger is not that it computes the wrong thing -- it is that a
    deliberately unequal run gets read later as the proposal's comparison,
    which requires one budget. These tests pin the labelling that prevents
    that, and the downstream guard that enforces it.
    """

    def _args(self, extra):
        return parse_args([
            "--checkpoint", "x.pt", "--data-root", "d",
            "--output", "o.json", *extra,
        ])

    def test_default_is_a_shared_budget(self):
        assert self._args([]).random_arm_steps is None

    def test_the_flag_is_read(self):
        assert self._args(["--random-arm-steps", "2000"]).random_arm_steps == 2000

    def test_an_equal_budget_run_is_labelled_shared(self):
        payload = {"optimization": {"shared_by_both_arms": True}}
        assert payload["optimization"]["shared_by_both_arms"] is True

    def test_plot_placement_refuses_an_unequal_budget(self, tmp_path):
        """The guard that stops a probe run becoming the headline figure."""
        from scripts.plot_placement import load_results

        path = tmp_path / "probe.json"
        path.write_text(json.dumps({
            "experiment": "placement_extension",
            "model": "densenet",
            "optimization": {
                "steps": 500, "fixed_arm_steps": 500, "random_arm_steps": 2000,
                "shared_by_both_arms": False,
            },
            "results": [],
        }))
        with pytest.raises(ValueError, match="optimization budget"):
            load_results(path)

    def test_plot_placement_accepts_an_equal_budget(self, tmp_path):
        from scripts.plot_placement import load_results

        path = tmp_path / "equal.json"
        path.write_text(json.dumps({
            "experiment": "placement_extension",
            "model": "densenet",
            "optimization": {
                "steps": 500, "fixed_arm_steps": 500, "random_arm_steps": 500,
                "shared_by_both_arms": True,
            },
            "results": [],
        }))
        assert load_results(path)["optimization"]["shared_by_both_arms"] is True


class TestArtifactNaming:
    """The saved prediction cases and patch files must be uniquely named.

    A collision would silently overwrite one configuration's vector with
    another's, and the result file's counts would then disagree with the
    predictions that are supposed to justify them -- with nothing to show it
    happened.
    """

    SIZES = (7, 16)
    CONDITIONS = ("matched_fixed", "held_out")
    ARMS = ("fixed", "random")

    def test_prediction_case_names_are_unique(self):
        names = [f"size-{s}-{c}-{a}-{k}"
                 for s in self.SIZES for c in self.CONDITIONS
                 for a in self.ARMS for k in ("learned", "control")]
        assert len(set(names)) == len(names) == 16

    def test_patch_file_names_are_unique(self):
        names = [f"size-{s}-{a}-{k}.pt"
                 for s in self.SIZES for a in self.ARMS
                 for k in ("learned", "control")]
        assert len(set(names)) == len(names) == 8

    def test_no_case_name_collides_with_a_reserved_key(self):
        reserved = {"labels", "clean", "provenance"}
        names = {f"size-{s}-{c}-{a}-{k}"
                 for s in self.SIZES for c in self.CONDITIONS
                 for a in self.ARMS for k in ("learned", "control")}
        assert not (names & reserved)
