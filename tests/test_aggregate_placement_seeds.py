"""Tests for cross-seed aggregation of the placement extension.

The job here is to decide whether a claim survives repetition, so the
dangerous failure is not a crash -- it is reporting "supported" for a cell
whose seeds disagree, or pooling runs that differ in more than the seed and
calling the resulting spread "seed variability".
"""

import json

import pytest

from scripts.aggregate_placement_seeds import (
    binomial_sd_pp,
    collect,
    load_runs,
    verdict,
)


def run(seed, gaps, *, shared=True, model="densenet", steps=500,
        checkpoint="a" * 64, split="b" * 64, held_out_fraction=0.25, total=4746):
    """A minimal placement run. `gaps` maps (size, condition) -> (fixed, random)."""
    results = []
    for (size, condition), (fixed, random_) in gaps.items():
        row = {"patch_size": size, "condition": condition,
               "held_out_limit": 6, "valid_limit": 26,
               "clean_accuracy": {"successes": total, "total": 5000,
                                  "rate": total / 5000}}
        for arm, gap in (("fixed_arm", fixed), ("random_arm", random_)):
            control = 200
            learned = round(control + gap / 100 * total)
            row[arm] = {
                "learned": {"successes": learned, "total": total,
                            "rate": learned / total},
                "control": {"successes": control, "total": total,
                            "rate": control / total},
                "gap_pp": (learned - control) / total * 100,
            }
        results.append(row)
    return {
        "experiment": "placement_extension",
        "model": model,
        "checkpoint_sha256": checkpoint,
        "split_content_sha256": split,
        "held_out_fraction": held_out_fraction,
        "optimization": {"steps": steps, "learning_rate": 0.05, "batch_size": 128,
                         "seed": seed, "optimizer": "Adam",
                         "shared_by_both_arms": shared},
        "results": results,
    }


def write(tmp_path, name, payload):
    path = tmp_path / name
    path.write_text(json.dumps(payload))
    return path


CELL = {(7, "held_out"): (-0.44, 8.79)}


class TestWhatMayBePooled:
    def test_a_single_run_is_refused(self, tmp_path):
        p = write(tmp_path, "a.json", run(42, CELL))
        with pytest.raises(ValueError, match="at least two runs"):
            load_runs([p])

    def test_a_budget_probe_is_refused(self, tmp_path):
        """Its arms have different step counts; pooling it would blend two
        different experiments into one variability estimate."""
        a = write(tmp_path, "a.json", run(42, CELL))
        b = write(tmp_path, "b.json", run(43, CELL, shared=False))
        with pytest.raises(ValueError, match="budget probe"):
            load_runs([a, b])

    @pytest.mark.parametrize("field,value", [
        ("model", "vgg"),
        ("checkpoint", "c" * 64),
        ("split", "d" * 64),
        ("held_out_fraction", 0.5),
        ("steps", 2000),
    ])
    def test_runs_differing_in_more_than_the_seed_are_refused(self, tmp_path, field, value):
        a = write(tmp_path, "a.json", run(42, CELL))
        b = write(tmp_path, "b.json", run(43, CELL, **{field: value}))
        with pytest.raises(ValueError, match="more than the seed"):
            load_runs([a, b])

    def test_a_repeated_seed_is_refused(self, tmp_path):
        """Two runs at one seed are a duplicate, not a repetition, and would
        report a spread of zero as if variability had been measured."""
        a = write(tmp_path, "a.json", run(42, CELL))
        b = write(tmp_path, "b.json", run(42, CELL))
        with pytest.raises(ValueError, match="share a seed"):
            load_runs([a, b])

    def test_a_field_missing_from_some_runs_does_not_reject_the_set(self, tmp_path, capsys):
        """Result files gained split_content_sha256 partway through the
        project, so the seed-42 run legitimately lacks it. Treating absent as
        a distinct value would reject a valid set of repetitions."""
        older = run(42, CELL)
        del older["split_content_sha256"]
        a = write(tmp_path, "a.json", older)
        b = write(tmp_path, "b.json", run(43, CELL))
        runs, seeds = load_runs([a, b])
        assert seeds == [42, 43]
        # The set is only as well identified as its weakest member, so say so.
        assert "split_content_sha256" in capsys.readouterr().out

    def test_a_field_present_everywhere_but_differing_is_still_refused(self, tmp_path):
        a = write(tmp_path, "a.json", run(42, CELL))
        b = write(tmp_path, "b.json", run(43, CELL, split="d" * 64))
        with pytest.raises(ValueError, match="split_content_sha256"):
            load_runs([a, b])

    def test_a_run_without_a_model_is_refused(self, tmp_path):
        payload = run(43, CELL)
        del payload["model"]
        a = write(tmp_path, "a.json", run(42, CELL))
        b = write(tmp_path, "b.json", payload)
        with pytest.raises(ValueError, match="does not record its model"):
            load_runs([a, b])

    def test_a_non_placement_file_is_refused(self, tmp_path):
        a = write(tmp_path, "a.json", run(42, CELL))
        b = write(tmp_path, "b.json", {**run(43, CELL), "experiment": "something_else"})
        with pytest.raises(ValueError, match="not a placement-extension run"):
            load_runs([a, b])

    def test_three_valid_runs_are_accepted(self, tmp_path):
        paths = [write(tmp_path, f"s{s}.json", run(s, CELL)) for s in (42, 43, 44)]
        runs, seeds = load_runs(paths)
        assert seeds == [42, 43, 44] and len(runs) == 3


class TestSignAgreement:
    """The property that licenses the strong wording."""

    def _rows(self, tmp_path, gaps_per_seed):
        paths = [write(tmp_path, f"s{s}.json", run(s, {(7, "held_out"): (g, 8.0)}))
                 for s, g in gaps_per_seed.items()]
        return collect(load_runs(paths)[0])

    def _fixed(self, rows):
        return next(r for r in rows if r["arm"] == "fixed_arm")

    def test_all_negative_seeds_are_sign_consistent(self, tmp_path):
        row = self._fixed(self._rows(tmp_path, {42: -0.44, 43: -0.51, 44: -0.38}))
        assert row["sign_consistent"] and row["all_negative"]

    def test_a_sign_flip_is_detected(self, tmp_path):
        row = self._fixed(self._rows(tmp_path, {42: -0.44, 43: +0.30, 44: -0.10}))
        assert not row["sign_consistent"]
        assert not row["all_negative"]
        assert "ZERO" in verdict(row)

    def test_all_positive_is_consistent_but_not_negative(self, tmp_path):
        row = self._fixed(self._rows(tmp_path, {42: +0.44, 43: +0.30}))
        assert row["sign_consistent"] and not row["all_negative"]

    def test_a_large_consistent_effect_reads_solid(self, tmp_path):
        row = self._fixed(self._rows(tmp_path, {42: 52.0, 43: 52.3, 44: 51.8}))
        assert verdict(row) == "SOLID"

    def test_a_small_consistent_effect_with_wide_spread_is_weak(self, tmp_path):
        row = self._fixed(self._rows(tmp_path, {42: 0.5, 43: 1.4, 44: 0.6}))
        assert "WEAK" in verdict(row)

    def test_the_range_is_reported_not_just_the_mean(self, tmp_path):
        row = self._fixed(self._rows(tmp_path, {42: -0.44, 43: -0.80, 44: -0.20}))
        assert row["low"] < row["mean"] < row["high"]
        assert row["spread"] == pytest.approx(row["high"] - row["low"])

    def test_per_seed_values_are_ordered_by_seed(self, tmp_path):
        rows = self._rows(tmp_path, {44: -0.1, 42: -0.4, 43: -0.2})
        assert self._fixed(rows)["seeds"] == [42, 43, 44]


class TestBinomialFloor:
    def test_an_empty_denominator_is_none(self):
        assert binomial_sd_pp(0, 0, 0) is None

    def test_the_floor_grows_as_the_denominator_shrinks(self):
        wide = binomial_sd_pp(187, 208, 4746)
        narrow = binomial_sd_pp(19, 21, 475)
        assert narrow > wide

    def test_the_known_cell_reproduces_its_published_floor(self):
        """7x7 unseen positions, fixed arm: 187 against 208 of 4,746."""
        assert binomial_sd_pp(187, 208, 4746) == pytest.approx(0.41, abs=0.01)
