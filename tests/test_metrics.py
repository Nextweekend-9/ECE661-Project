"""CPU tests for the shared evaluation metric definitions."""

import pytest
import torch

from evaluation.metrics import (
    PredictionRecord,
    Rate,
    clean_accuracy,
    common_clean_correct,
    targeted_asr,
    untargeted_asr,
)


def record(labels, clean, patched=None):
    return PredictionRecord(
        labels=torch.tensor(labels),
        clean_predictions=torch.tensor(clean),
        patched_predictions=None if patched is None else torch.tensor(patched),
    )


class TestRate:
    def test_rate_is_successes_over_total(self):
        assert Rate(3, 4).rate == 0.75

    def test_empty_denominator_is_none_not_zero(self):
        assert Rate(0, 0).rate is None
        assert "n/a" in str(Rate(0, 0))

    def test_str_reports_explicit_counts(self):
        assert str(Rate(3, 4)) == "0.7500 (3/4)"

    @pytest.mark.parametrize("successes,total", [(-1, 4), (1, -1), (5, 4)])
    def test_rejects_impossible_counts(self, successes, total):
        with pytest.raises(ValueError):
            Rate(successes, total)


class TestPredictionRecord:
    def test_rejects_length_mismatch(self):
        with pytest.raises(ValueError, match="equal length"):
            PredictionRecord(
                labels=torch.tensor([0, 1]), clean_predictions=torch.tensor([0]),
            )

    def test_rejects_non_integer_dtype(self):
        with pytest.raises(TypeError, match="integer"):
            PredictionRecord(
                labels=torch.tensor([0.0, 1.0]), clean_predictions=torch.tensor([0, 1]),
            )

    def test_rejects_multidimensional(self):
        with pytest.raises(ValueError, match="1-D"):
            PredictionRecord(
                labels=torch.zeros(2, 2, dtype=torch.long),
                clean_predictions=torch.zeros(2, 2, dtype=torch.long),
            )

    def test_metrics_requiring_patched_predictions_fail_clearly(self):
        bare = record([0, 1], [0, 1])
        with pytest.raises(ValueError, match="patched"):
            untargeted_asr(bare)


class TestCleanAccuracy:
    def test_counts_every_image_in_the_denominator(self):
        result = clean_accuracy(record([0, 1, 2, 3], [0, 1, 9, 9]))
        assert (result.successes, result.total) == (2, 4)
        assert result.rate == 0.5


class TestUntargetedASR:
    def test_denominator_is_clean_correct_images_only(self):
        # image 2 is misclassified when clean, so it is not eligible even
        # though its patched prediction also differs from the label.
        result = untargeted_asr(record([0, 1, 2], [0, 1, 9], [5, 1, 5]))
        assert (result.successes, result.total) == (1, 2)

    def test_success_is_any_label_change(self):
        result = untargeted_asr(record([0, 0, 0], [0, 0, 0], [1, 2, 0]))
        assert (result.successes, result.total) == (2, 3)

    def test_no_clean_correct_images_gives_none_not_zero(self):
        result = untargeted_asr(record([0, 1], [5, 5], [5, 5]))
        assert result.total == 0
        assert result.rate is None


class TestTargetedASR:
    def test_excludes_images_whose_true_label_is_the_target(self):
        # Image 0 is already a 7; it must not inflate the denominator or the
        # numerator just because the patched prediction stays 7.
        result = targeted_asr(record([7, 1, 2], [7, 1, 2], [7, 7, 3]), target_class=7)
        assert (result.successes, result.total) == (1, 2)

    def test_denominator_also_requires_clean_correctness(self):
        result = targeted_asr(record([1, 2], [9, 2], [7, 7]), target_class=7)
        assert (result.successes, result.total) == (1, 1)

    def test_success_requires_exactly_the_target_class(self):
        result = targeted_asr(record([1, 2], [1, 2], [7, 3]), target_class=7)
        assert (result.successes, result.total) == (1, 2)

    def test_all_images_are_the_target_class_gives_none(self):
        result = targeted_asr(record([7, 7], [7, 7], [7, 7]), target_class=7)
        assert result.total == 0
        assert result.rate is None


class TestSubsets:
    def test_subset_restricts_the_denominator(self):
        full = record([0, 1, 2, 3], [0, 1, 2, 3], [9, 9, 2, 3])
        subset = torch.tensor([True, True, False, False])
        assert (untargeted_asr(full, subset).successes, untargeted_asr(full, subset).total) == (2, 2)
        assert untargeted_asr(full).total == 4

    def test_subset_must_be_boolean_and_aligned(self):
        full = record([0, 1], [0, 1], [1, 0])
        with pytest.raises(TypeError, match="boolean"):
            untargeted_asr(full, torch.tensor([1, 0]))
        with pytest.raises(ValueError, match="same length"):
            untargeted_asr(full, torch.tensor([True]))


class TestCommonCleanCorrect:
    def test_intersects_clean_correctness_across_models(self):
        a = record([0, 1, 2, 3], [0, 1, 2, 9])
        b = record([0, 1, 2, 3], [0, 1, 9, 3])
        assert common_clean_correct([a, b]).tolist() == [True, True, False, False]

    def test_single_record_is_its_own_clean_correct_mask(self):
        a = record([0, 1], [0, 9])
        assert common_clean_correct([a]).tolist() == [True, False]

    def test_rejects_misaligned_records(self):
        a = record([0, 1], [0, 1])
        b = record([1, 0], [1, 0])
        with pytest.raises(ValueError, match="identical labels"):
            common_clean_correct([a, b])

    def test_rejects_empty_input(self):
        with pytest.raises(ValueError, match="empty"):
            common_clean_correct([])

    def test_transfer_comparison_uses_a_shared_denominator(self):
        # Source and target models disagree on which images they get right;
        # the shared subset makes their ASRs directly comparable.
        source = record([0, 1, 2, 3], [0, 1, 2, 9], [5, 5, 2, 5])
        target = record([0, 1, 2, 3], [0, 1, 9, 3], [5, 1, 5, 5])
        shared = common_clean_correct([source, target])

        assert untargeted_asr(source, shared).total == 2
        assert untargeted_asr(target, shared).total == 2
        assert untargeted_asr(source, shared).successes == 2
        assert untargeted_asr(target, shared).successes == 1
