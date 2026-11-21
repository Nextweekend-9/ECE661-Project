"""The final-result figures read the committed test-split files consistently."""

import json
import shutil
import statistics
from pathlib import Path

import pytest

from scripts import plot_final_results as plots

ROOT = Path("final_results")
pytestmark = pytest.mark.skipif(
    not (ROOT / "transfer" / "untargeted" / "results.csv").exists(),
    reason="final results not present")


def test_untargeted_series_has_three_seeds_per_cell():
    series = plots.untargeted_series(ROOT)
    assert set(series) == {"resnet", "densenet", "vgg"}
    for by_size in series.values():
        assert sorted(by_size) == list(plots.SIZES)


def test_series_means_match_summary():
    series = plots.untargeted_series(ROOT)
    summary = json.loads((ROOT / "transfer" / "untargeted" / "summary.json").read_text())
    for entry in summary["test_split_across_seeds"]:
        values = series[entry["receiving_model"]][entry["patch_size"]]
        assert statistics.mean(v[0] for v in values.values()) == pytest.approx(
            entry["learned_asr"]["mean"] * 100, abs=1e-9)


def test_all_figures_render(tmp_path):
    shutil.copytree(ROOT, tmp_path / "final_results")
    assert plots.main(["--root", str(tmp_path / "final_results")]) == 0
    for name in ("transfer/untargeted/asr_vs_patch_size.png",
                 "transfer/untargeted/transferability_table.md",
                 "transfer/targeted/targeted_gap_heatmap.png",
                 "transfer/targeted/targeted_16x16_by_seed.png",
                 "placement/fixed_vs_random.png",
                 "placement/validation_vs_test.png"):
        assert (tmp_path / "final_results" / name).stat().st_size > 0
