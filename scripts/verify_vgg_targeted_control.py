"""Independently audit staged VGG targeted control tables and plot pixels."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SIZES = (3, 5, 7, 16)
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def key(row):
    return int(row["target_class"]), int(row["patch_size"]), int(row["seed"])


def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-10), (a, b)


def image_equal(fig, path):
    buf = io.BytesIO()
    fig.savefig(buf, dpi=300)
    plt.close(fig)
    buf.seek(0)
    with Image.open(buf) as generated, Image.open(path) as saved:
        assert np.array_equal(np.asarray(generated), np.asarray(saved)), path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    args = parser.parse_args()
    stage, original = args.staged, args.original
    new, old = rows(stage / "results.csv"), rows(original / "results.csv")
    comparison = {key(r): r for r in rows(stage / "validation_comparison.csv")}
    old_comparison = {key(r): r for r in rows(original / "validation_comparison.csv")}
    previous = {key(r): r for r in old}
    assert len(new) == len(previous) == len(comparison) == len(old_comparison) == 44
    assert len({key(r) for r in new}) == 44
    summary = json.loads((stage / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((stage / "evaluation_manifest.json").read_text(encoding="utf-8"))
    cases = {(c["config"]["target"], c["config"]["size"], c["config"]["seed"]): c for c in manifest["cases"]}
    assert len(cases) == 44 and set(cases) == set(previous)
    for r in new:
        k = key(r)
        for field, value in previous[k].items():
            assert r[field] == value, (k, field, r[field], value)
        c = comparison[k]
        for field, value in old_comparison[k].items():
            assert c[field] == value, (k, field, c[field], value)
        assert int(r["clean_correct"]) == 9293 and int(r["total"]) == 10000
        n, learned, random = (int(r[x]) for x in ("eligible", "successes", "random_successes"))
        assert 0 <= learned <= n and 0 <= random <= n
        close(r["targeted_asr_pct"], 100 * learned / n)
        close(r["random_asr_pct"], 100 * random / n)
        close(r["improvement_percentage_points"], float(r["targeted_asr_pct"]) - float(r["random_asr_pct"]))
        assert int(c["test_eligible"]) == n and int(c["test_random_successes"]) == random
        close(c["test_random_asr_pct"], r["random_asr_pct"])
        case = cases[k]
        assert (case["clean_correct"], case["eligible"], case["learned_successes"], case["random_successes"]) == (9293, n, learned, random)
        val = json.loads(Path(case["validation_summary"]).read_text(encoding="utf-8"))
        assert (int(c["validation_eligible"]), int(c["validation_random_successes"])) == (val["denominator"], val["random_numerator"])
        close(c["validation_random_asr_pct"], 100 * val["random_numerator"] / val["denominator"])
        close(c["random_test_minus_validation_percentage_points"], float(c["test_random_asr_pct"]) - float(c["validation_random_asr_pct"]))
        assert hashlib.sha256(Path(case["patch_path"]).read_bytes()).hexdigest() == case["patch_sha256"] == val["patch_file_sha256"]
    learned_matrix, random_matrix, gap_matrix = [], [], []
    for size in SIZES:
        lrow, rrow, grow = [], [], []
        for target in range(10):
            group = [r for r in new if key(r)[:2] == (target, size)]
            learned = [float(r["targeted_asr_pct"]) for r in group]
            random = [float(r["random_asr_pct"]) for r in group]
            gaps = [float(r["improvement_percentage_points"]) for r in group]
            aggregate = next(a for a in summary["per_configuration"] if a["target_class"] == target and a["patch_size"] == size)
            assert aggregate["seeds"] == len(group)
            for field, values in (("mean_asr_pct", learned), ("mean_random_asr_pct", random), ("mean_improvement_percentage_points", gaps)):
                close(aggregate[field], statistics.mean(values))
            for field, values in (("sample_std_percentage_points", learned), ("random_seed_sample_std_percentage_points", random), ("gap_seed_sample_std_percentage_points", gaps)):
                if len(values) > 1: close(aggregate[field], statistics.stdev(values))
                else: assert aggregate[field] is None
            lrow.append(statistics.mean(learned)); rrow.append(statistics.mean(random)); grow.append(statistics.mean(gaps))
        learned_matrix.append(lrow); random_matrix.append(rrow); gap_matrix.append(grow)
    learned_matrix, random_matrix, gap_matrix = map(np.array, (learned_matrix, random_matrix, gap_matrix))
    close(summary["overall_mean_of_configuration_means_pct"], learned_matrix.mean())
    close(summary["overall_mean_random_asr_pct"], random_matrix.mean())
    close(summary["overall_mean_improvement_percentage_points"], gap_matrix.mean())
    assert np.allclose(gap_matrix, learned_matrix-random_matrix, rtol=0, atol=1e-10)
    for values, name, title, cmap, limits in ((random_matrix, "random_asr_heatmap", "Random targeted test ASR (%)", "viridis", (0, 100)), (learned_matrix-random_matrix, "targeted_gap_heatmap", "Learned minus random targeted ASR (percentage points)", "coolwarm", (-100, 100))):
        fig, ax = plt.subplots(figsize=(10,4)); im=ax.imshow(values, vmin=limits[0], vmax=limits[1], cmap=cmap, aspect="auto"); ax.set_xticks(range(10), CLASSES, rotation=45, ha="right"); ax.set_yticks(range(4), [f"{s}x{s}" for s in SIZES]); ax.set_title(title + "\nSeed mean per class"); fig.colorbar(im, ax=ax); fig.tight_layout(); image_equal(fig, stage / f"{name}.png")
    fig, ax = plt.subplots()
    ax.errorbar(SIZES, learned_matrix.mean(axis=1), yerr=learned_matrix.std(axis=1, ddof=1), marker="o", capsize=4, label="Learned")
    ax.errorbar(SIZES, random_matrix.mean(axis=1), yerr=random_matrix.std(axis=1, ddof=1), marker="o", capsize=4, label="Random")
    ax.set_xticks(SIZES); ax.set_xlabel("Patch side (pixels)"); ax.set_ylabel("Targeted ASR (%)"); ax.set_title("Equal class means after seed averaging\nError bars: sample SD across classes (not seeds)"); ax.legend(); fig.tight_layout(); image_equal(fig, stage / "learned_vs_random_asr.png")
    print("Verified 44 rows, original fields, validation counts, 40 class/size aggregates, seed SDs, manifest and three plot pixel arrays.")
    for size, learned, random, gap in zip(SIZES, learned_matrix.mean(axis=1), random_matrix.mean(axis=1), gap_matrix.mean(axis=1)):
        print(f"{size}x{size}: learned {learned:.6f}%, random {random:.6f}%, gap {gap:+.6f} pp")


if __name__ == "__main__":
    main()
