"""Tests for the common clean-correct subset analysis.

This analysis exists to remove one confound: the three models are otherwise
scored on three different image sets. That only works if the runs are
aligned image by image, so the dangerous failure is silently intersecting
misaligned vectors and reporting a confidently wrong ordering.
"""

import numpy as np
import pytest

from evaluation.records import save_predictions
from scripts.common_subset_transfer import common_mask, load_runs, score


def write(tmp_path, name, *, model, labels, clean, cases, split="s" * 64):
    return save_predictions(
        tmp_path / name, labels=np.array(labels), clean_predictions=np.array(clean),
        cases={k: np.array(v) for k, v in cases.items()},
        provenance={"receiving_model": model, "split_content_sha256": split},
    )


LABELS = [0, 1, 2, 3, 4]


class TestAlignmentIsEnforced:
    def test_different_labels_are_refused(self, tmp_path):
        """A different split or a shuffled loader would land here."""
        a = write(tmp_path, "a.npz", model="densenet", labels=LABELS,
                  clean=LABELS, cases={"size-3-learned": [9] * 5})
        b = write(tmp_path, "b.npz", model="vgg", labels=[4, 3, 2, 1, 0],
                  clean=[4, 3, 2, 1, 0], cases={"size-3-learned": [9] * 5})
        with pytest.raises(ValueError, match="not aligned"):
            load_runs([a, b])

    def test_different_splits_are_refused(self, tmp_path):
        a = write(tmp_path, "a.npz", model="densenet", labels=LABELS,
                  clean=LABELS, cases={"size-3-learned": [9] * 5}, split="a" * 64)
        b = write(tmp_path, "b.npz", model="vgg", labels=LABELS,
                  clean=LABELS, cases={"size-3-learned": [9] * 5}, split="b" * 64)
        with pytest.raises(ValueError, match="different splits"):
            load_runs([a, b])

    def test_the_same_model_twice_is_refused(self, tmp_path):
        a = write(tmp_path, "a.npz", model="vgg", labels=LABELS, clean=LABELS,
                  cases={"size-3-learned": [9] * 5})
        b = write(tmp_path, "b.npz", model="vgg", labels=LABELS, clean=LABELS,
                  cases={"size-3-learned": [9] * 5})
        with pytest.raises(ValueError, match="same model"):
            load_runs([a, b])

    def test_one_model_is_refused(self, tmp_path):
        a = write(tmp_path, "a.npz", model="vgg", labels=LABELS, clean=LABELS,
                  cases={"size-3-learned": [9] * 5})
        with pytest.raises(ValueError, match="at least two models"):
            load_runs([a])

    def test_runs_sharing_no_configuration_are_refused(self, tmp_path):
        a = write(tmp_path, "a.npz", model="densenet", labels=LABELS,
                  clean=LABELS, cases={"size-3-learned": [9] * 5})
        b = write(tmp_path, "b.npz", model="vgg", labels=LABELS, clean=LABELS,
                  cases={"size-16-learned": [9] * 5})
        with pytest.raises(ValueError, match="share no evaluated configuration"):
            load_runs([a, b])

    def test_an_aligned_pair_is_accepted(self, tmp_path):
        a = write(tmp_path, "a.npz", model="densenet", labels=LABELS,
                  clean=LABELS, cases={"size-3-learned": [9] * 5})
        b = write(tmp_path, "b.npz", model="vgg", labels=LABELS, clean=LABELS,
                  cases={"size-3-learned": [9] * 5})
        runs, cases = load_runs([a, b])
        assert len(runs) == 2 and cases == ["size-3-learned"]


class TestTheIntersection:
    def _runs(self, tmp_path, clean_a, clean_b, case_a, case_b):
        a = write(tmp_path, "a.npz", model="densenet", labels=LABELS,
                  clean=clean_a, cases={"size-3-learned": case_a})
        b = write(tmp_path, "b.npz", model="vgg", labels=LABELS,
                  clean=clean_b, cases={"size-3-learned": case_b})
        return load_runs([a, b])[0]

    def test_it_is_the_intersection_not_the_union(self, tmp_path):
        # A right on 0,1,2 ; B right on 1,2,3. Intersection is 1,2.
        runs = self._runs(tmp_path, [0, 1, 2, 9, 9], [9, 1, 2, 3, 9],
                          [5] * 5, [5] * 5)
        assert common_mask(runs).tolist() == [False, True, True, False, False]

    def test_scoring_uses_only_the_subset(self, tmp_path):
        runs = self._runs(tmp_path, [0, 1, 2, 9, 9], [9, 1, 2, 3, 9],
                          [5, 5, 2, 5, 5], [5] * 5)
        mask = common_mask(runs)
        # On the intersection (images 1 and 2): image 1 flips, image 2 does not.
        assert score(runs[0], "size-3-learned", mask) == (1, 2)

    def test_the_subset_is_never_larger_than_any_model_alone(self, tmp_path):
        runs = self._runs(tmp_path, [0, 1, 2, 9, 9], [9, 1, 2, 3, 9],
                          [5] * 5, [5] * 5)
        n = int(common_mask(runs).sum())
        for run in runs:
            assert n <= int((run["clean"] == run["labels"]).sum())

    def test_identical_models_give_the_full_clean_correct_set(self, tmp_path):
        runs = self._runs(tmp_path, LABELS, LABELS, [5] * 5, [5] * 5)
        assert int(common_mask(runs).sum()) == 5

    def test_an_empty_intersection_is_representable(self, tmp_path):
        """Disjoint correctness is degenerate but must not crash."""
        runs = self._runs(tmp_path, [0, 1, 9, 9, 9], [9, 9, 2, 3, 4],
                          [5] * 5, [5] * 5)
        mask = common_mask(runs)
        assert int(mask.sum()) == 0
        assert score(runs[0], "size-3-learned", mask) == (0, 0)
