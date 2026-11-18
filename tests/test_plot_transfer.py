"""Tests for the transfer figure and table generator.

The figure is a deliverable, so the checks here are about the numbers it
states rather than its appearance: a mislabelled denominator in a report
figure is a factual error, not a style problem.
"""

import csv
import json

import pytest

from scripts.plot_transfer import load_results, table_rows, write_tables


def record(model, setting="transfer"):
    return {
        "receiving_model": model,
        "setting": setting,
        "results": [
            {
                "patch_size": 3, "location": [29, 29],
                "clean_accuracy": {"successes": 4746, "total": 5000, "rate": 0.9492},
                "learned_patch_asr": {"successes": 39, "total": 4746, "rate": 39 / 4746},
                "random_patch_asr": {"successes": 33, "total": 4746, "rate": 33 / 4746},
            },
            {
                "patch_size": 16, "location": [16, 16],
                "clean_accuracy": {"successes": 4746, "total": 5000, "rate": 0.9492},
                "learned_patch_asr": {"successes": 2292, "total": 4746, "rate": 2292 / 4746},
                "random_patch_asr": {"successes": 1034, "total": 4746, "rate": 1034 / 4746},
            },
        ],
    }


def write(tmp_path, payload, name):
    path = tmp_path / name
    path.write_text(json.dumps(payload))
    return str(path)


class TestOrdering:
    def test_white_box_source_sorts_first(self, tmp_path):
        paths = [
            write(tmp_path, record("vgg"), "vgg.json"),
            write(tmp_path, record("resnet", "white_box_source"), "resnet.json"),
            write(tmp_path, record("densenet"), "densenet.json"),
        ]
        order = [r["receiving_model"] for r in load_results(paths)]
        assert order[0] == "resnet"

    def test_transfer_rows_are_alphabetical(self, tmp_path):
        paths = [
            write(tmp_path, record("vgg"), "vgg.json"),
            write(tmp_path, record("densenet"), "densenet.json"),
        ]
        assert [r["receiving_model"] for r in load_results(paths)] == ["densenet", "vgg"]


class TestTableContent:
    def test_asr_denominator_is_clean_correct_not_split_size(self):
        rows = list(table_rows([record("densenet")]))
        # The clean-accuracy denominator is every validation image (5000);
        # the ASR denominator is only the clean-correct ones (4746).
        assert rows[0]["clean_correct"] == "4746/5000"
        assert rows[0]["learned_count"].endswith("/4746")
        assert rows[0]["random_count"].endswith("/4746")

    def test_gap_is_learned_minus_random_in_points(self):
        rows = list(table_rows([record("densenet")]))
        expected = (2292 / 4746 - 1034 / 4746) * 100
        assert float(rows[1]["gap_pp"]) == pytest.approx(expected, abs=0.01)

    def test_gap_sign_is_explicit(self):
        rows = list(table_rows([record("densenet")]))
        assert all(row["gap_pp"][0] in "+-" for row in rows)

    def test_an_empty_denominator_reports_na_rather_than_zero(self):
        payload = record("densenet")
        for key in ("learned_patch_asr", "random_patch_asr"):
            payload["results"][0][key] = {"successes": 0, "total": 0, "rate": None}
        rows = list(table_rows([payload]))
        assert rows[0]["learned_asr"] == "n/a"
        assert rows[0]["random_asr"] == "n/a"
        assert rows[0]["gap_pp"] == "n/a"

    def test_model_names_are_humanised(self):
        rows = list(table_rows([record("densenet")]))
        assert rows[0]["receiving_model"] == "DenseNet-BC"


class TestTableFiles:
    def test_csv_and_markdown_agree_on_every_row(self, tmp_path):
        rows = write_tables([record("densenet"), record("vgg")], tmp_path)
        with open(tmp_path / "transfer-table.csv", encoding="utf-8") as handle:
            written = list(csv.DictReader(handle))
        assert len(written) == len(rows) == 4
        markdown = (tmp_path / "transfer-table.md").read_text()
        for row in rows:
            assert row["learned_count"] in markdown

    def test_markdown_states_the_control_is_not_an_attack(self, tmp_path):
        write_tables([record("densenet")], tmp_path)
        text = (tmp_path / "transfer-table.md").read_text()
        assert "occlusion control, not" in text


def test_figure_is_written_for_both_formats(tmp_path):
    from scripts.plot_transfer import plot_curves

    plot_curves([record("densenet"), record("vgg")], tmp_path)
    for name in ("transfer-asr-vs-size.pdf", "transfer-asr-vs-size.png"):
        assert (tmp_path / name).stat().st_size > 0


class TestTargetedRunsAreRefused:
    """artifacts/transfer/ holds both attack types, so the obvious glob
    `--results artifacts/transfer/*.json` matches the targeted runs too.

    Before the guard, that silently produced 92 table rows where 12 belong:
    the 80 targeted rows were folded into the untargeted figure and CSV with
    their own, incompatible denominators, and nothing in the output revealed
    it. A wrong table that looks complete is worse than a crash.
    """

    def _write(self, path, payload):
        path.write_text(json.dumps(payload))
        return path

    def _untargeted(self, model="densenet"):
        return {
            "receiving_model": model,
            "setting": "transfer",
            "results": [],
        }

    def test_a_targeted_run_is_refused(self, tmp_path):
        path = self._write(tmp_path / "t.json",
                           {**self._untargeted(), "attack_type": "targeted"})
        with pytest.raises(ValueError, match="targeted run"):
            load_results([path])

    def test_the_error_names_the_offending_file(self, tmp_path):
        path = self._write(tmp_path / "vgg-targeted.json",
                           {**self._untargeted("vgg"), "attack_type": "targeted"})
        with pytest.raises(ValueError, match="vgg-targeted.json"):
            load_results([path])

    def test_one_targeted_file_among_untargeted_ones_still_fails(self, tmp_path):
        """The realistic case: a glob that mostly matches the right files."""
        good = self._write(tmp_path / "a.json", self._untargeted("densenet"))
        bad = self._write(tmp_path / "b.json",
                          {**self._untargeted("vgg"), "attack_type": "targeted"})
        with pytest.raises(ValueError, match="targeted run"):
            load_results([good, bad])

    def test_untargeted_runs_are_still_accepted(self, tmp_path):
        """The guard must not reject files that omit attack_type entirely:
        the three committed untargeted runs predate that field."""
        a = self._write(tmp_path / "a.json", self._untargeted("densenet"))
        b = self._write(tmp_path / "b.json",
                        {**self._untargeted("resnet"), "setting": "white_box_source"})
        records = load_results([a, b])
        assert len(records) == 2
        # White-box sorts first so it reads as the leftmost panel.
        assert records[0]["setting"] == "white_box_source"

    def test_an_explicit_untargeted_attack_type_is_accepted(self, tmp_path):
        path = self._write(tmp_path / "a.json",
                           {**self._untargeted(), "attack_type": "untargeted"})
        assert len(load_results([path])) == 1
