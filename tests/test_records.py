"""Tests for persisting predictions and patches.

These files exist so that later analysis -- a confusion matrix, a common
clean-correct subset, someone re-checking an ASR -- does not need the
original run. The failure that matters is therefore a file that loads
cleanly but has lost the information, or one whose provenance can be
separated from its data.
"""

import json

import numpy as np
import pytest
import torch

from evaluation.records import (
    load_predictions,
    save_patch,
    save_predictions,
)

PROV = {"model": "densenet", "checkpoint_sha256": "a" * 64}


class TestPredictionRoundTrip:
    def test_values_survive_exactly(self, tmp_path):
        labels = torch.tensor([0, 9, 4, 4, 7])
        clean = torch.tensor([0, 9, 4, 1, 7])
        cases = {"size-16-learned": torch.tensor([3, 3, 3, 3, 3]),
                 "size-16-control": torch.tensor([0, 9, 2, 1, 7])}
        path = save_predictions(tmp_path / "p.npz", labels=labels,
                                clean_predictions=clean, cases=cases,
                                provenance=PROV)
        got_labels, got_clean, got_cases, got_prov = load_predictions(path)
        assert got_labels.tolist() == labels.tolist()
        assert got_clean.tolist() == clean.tolist()
        assert set(got_cases) == set(cases)
        for name, vector in cases.items():
            assert got_cases[name].tolist() == vector.tolist()
        assert got_prov == PROV

    def test_an_asr_recomputes_from_the_file(self, tmp_path):
        """The point of saving these: the numbers must be re-derivable."""
        labels = torch.tensor([0, 1, 2, 3])
        clean = torch.tensor([0, 1, 2, 9])       # last one is clean-wrong
        patched = torch.tensor([5, 1, 5, 5])     # two of three eligible flip
        path = save_predictions(tmp_path / "p.npz", labels=labels,
                                clean_predictions=clean,
                                cases={"c": patched}, provenance=PROV)
        got_labels, got_clean, got_cases, _ = load_predictions(path)
        eligible = got_clean == got_labels
        successes = (got_cases["c"] != got_labels) & eligible
        assert (int(successes.sum()), int(eligible.sum())) == (2, 3)

    def test_provenance_travels_inside_the_file(self, tmp_path):
        """A sidecar JSON could be separated from the data it describes."""
        path = save_predictions(tmp_path / "p.npz", labels=torch.tensor([1]),
                                clean_predictions=torch.tensor([1]),
                                cases={}, provenance=PROV)
        assert list(tmp_path.iterdir()) == [path]
        with np.load(path) as data:
            assert json.loads(str(data["provenance"])) == PROV

    def test_it_loads_without_pickle(self, tmp_path):
        """allow_pickle=False, so a result file can never execute code."""
        path = save_predictions(tmp_path / "p.npz", labels=torch.tensor([1, 2]),
                                clean_predictions=torch.tensor([1, 2]),
                                cases={"c": torch.tensor([3, 3])},
                                provenance=PROV)
        with np.load(path, allow_pickle=False) as data:
            assert data["labels"].tolist() == [1, 2]

    def test_numpy_input_is_accepted(self, tmp_path):
        path = save_predictions(tmp_path / "p.npz", labels=np.array([1, 2]),
                                clean_predictions=np.array([1, 2]),
                                cases={"c": np.array([3, 3])}, provenance=PROV)
        assert load_predictions(path)[0].tolist() == [1, 2]

    def test_the_file_is_small(self, tmp_path):
        """5,000 images x 9 cases must not be a burden to commit."""
        n = 5000
        rng = np.random.default_rng(0)
        cases = {f"case-{i}": rng.integers(0, 10, n) for i in range(9)}
        path = save_predictions(tmp_path / "p.npz",
                                labels=rng.integers(0, 10, n),
                                clean_predictions=rng.integers(0, 10, n),
                                cases=cases, provenance=PROV)
        # Random labels are the worst case; real predictions compress far more.
        assert path.stat().st_size < 60_000


class TestPredictionsAreRefusedWhenWrong:
    def test_mismatched_lengths_are_refused(self, tmp_path):
        with pytest.raises(ValueError, match="differ in length"):
            save_predictions(tmp_path / "p.npz", labels=torch.tensor([1, 2]),
                             clean_predictions=torch.tensor([1]), cases={},
                             provenance=PROV)

    def test_a_case_of_the_wrong_length_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="differs in length"):
            save_predictions(tmp_path / "p.npz", labels=torch.tensor([1, 2]),
                             clean_predictions=torch.tensor([1, 2]),
                             cases={"c": torch.tensor([1])}, provenance=PROV)

    @pytest.mark.parametrize("name", ["labels", "clean", "provenance"])
    def test_a_reserved_case_name_is_refused(self, tmp_path, name):
        """Silently overwriting the labels would corrupt every later ASR."""
        with pytest.raises(ValueError, match="reserved"):
            save_predictions(tmp_path / "p.npz", labels=torch.tensor([1]),
                             clean_predictions=torch.tensor([1]),
                             cases={name: torch.tensor([1])}, provenance=PROV)

    def test_a_2d_vector_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="1-D"):
            save_predictions(tmp_path / "p.npz",
                             labels=torch.tensor([[1, 2], [3, 4]]),
                             clean_predictions=torch.tensor([1, 2]), cases={},
                             provenance=PROV)

    def test_out_of_range_values_are_refused(self, tmp_path):
        with pytest.raises(ValueError, match="int8"):
            save_predictions(tmp_path / "p.npz", labels=torch.tensor([9999]),
                             clean_predictions=torch.tensor([1]), cases={},
                             provenance=PROV)


class TestPatches:
    def test_the_tensor_round_trips_exactly(self, tmp_path):
        patch = torch.rand(3, 7, 7)
        path, image = save_patch(tmp_path / "p.pt", patch, provenance=PROV)
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        assert torch.equal(loaded["patch"], patch)
        assert loaded["provenance"] == PROV

    def test_an_image_is_written_beside_it(self, tmp_path):
        path, image = save_patch(tmp_path / "p.pt", torch.rand(3, 16, 16),
                                 provenance=PROV)
        assert image.suffix == ".png" and image.stat().st_size > 0
        assert image.parent == path.parent

    def test_a_tiny_patch_renders_large_enough_to_see(self, tmp_path):
        """A 3x3 patch at native size is three pixels wide and useless."""
        from PIL import Image
        _, image = save_patch(tmp_path / "p.pt", torch.rand(3, 3, 3),
                              provenance=PROV, zoom=24)
        assert min(Image.open(image).size) >= 60

    def test_saving_does_not_mutate_or_alias_the_patch(self, tmp_path):
        patch = torch.rand(3, 5, 5)
        before = patch.clone()
        path, _ = save_patch(tmp_path / "p.pt", patch, provenance=PROV)
        torch.load(path, map_location="cpu", weights_only=False)["patch"].zero_()
        assert torch.equal(patch, before)

    @pytest.mark.parametrize("bad", [
        torch.rand(7, 7),            # missing the channel axis
        torch.rand(1, 7, 7),         # greyscale
    ])
    def test_a_wrong_shape_is_refused(self, tmp_path, bad):
        with pytest.raises(ValueError, match=r"\[3, H, W\]"):
            save_patch(tmp_path / "p.pt", bad, provenance=PROV)

    @pytest.mark.parametrize("bad", [
        torch.full((3, 4, 4), 1.5),
        torch.full((3, 4, 4), -0.1),
    ])
    def test_pixels_outside_the_valid_image_range_are_refused(self, tmp_path, bad):
        """The proposal constrains the patch to the valid image range; a patch
        outside it means the projection step was skipped."""
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            save_patch(tmp_path / "p.pt", bad, provenance=PROV)
