"""Figures and tables for the transfer and placement FINAL (test-split) results.

Reads only files already written by scripts/summarize_final_results.py
(results.csv, summary.json, validation_comparison.csv) plus the ResNet
white-box test results in final_results/resnet/untargeted/results.csv. No
model is run. Writes, next to the data each figure shows:

  final_results/transfer/untargeted/
      asr_vs_patch_size.png       learned vs random control, one panel per model
      transferability_table.csv   seed mean, range and ratio per model and size
      transferability_table.md
      validation_vs_test.png
  final_results/transfer/targeted/
      targeted_gap_heatmap.png    seed-mean gap, 10 targets x 4 sizes
      targeted_16x16_by_seed.png  per-seed gap per target at 16x16
      validation_vs_test.png
  final_results/placement/
      fixed_vs_random.png         seed-mean gap with per-seed points
      validation_vs_test.png

Design choices:

  - Learned and control share one panel per model, so the vertical gap
    between them (the effect of optimization over occlusion) is what is read.
  - Seeds are shown as individual gray points with distinct marker shapes,
    never as extra colors, so color keeps one meaning per figure.
  - Patch-size axes are log-scaled over the measured sizes 3, 5, 7, 16.

    python -m scripts.plot_final_results --root final_results
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

# The same validated palette slots as scripts/plot_transfer.py.
BLUE = "#2a78d6"
ORANGE = "#eb6834"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
MUTED = "#898781"
GRID = "#e4e3df"

SEEDS = ("42", "43", "44")
SEED_MARKERS = {"42": "o", "43": "s", "44": "^"}
SIZES = (3, 5, 7, 16)
CLASS_NAMES = ("airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck")
MODEL_LABELS = {"resnet": "ResNet-18 (white-box)", "densenet": "DenseNet-BC",
                "vgg": "VGG16-BN"}
DPI = 200


def read_csv(path: Path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def exact(row):
    """(learned %, control %, gap pp) from the integer counts, not the rounded rates."""
    total = int(row["eligible"])
    learned = int(row["learned_successes"]) / total * 100
    control = int(row["control_successes"]) / total * 100
    return learned, control, learned - control


def style(axes):
    axes.set_facecolor(SURFACE)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(GRID)
    axes.tick_params(colors=INK_SOFT, labelsize=8.5, length=0)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)


def size_axis(axes):
    axes.set_xscale("log")
    axes.xaxis.set_major_locator(FixedLocator(SIZES))
    axes.xaxis.set_minor_locator(NullLocator())
    axes.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}x{int(v)}"))
    axes.set_xlim(2.6, 19)
    axes.set_xlabel("Patch size (log scale)", fontsize=9, color=INK_SOFT)


def seed_legend(figure, extra=()):
    handles = list(extra) + [
        plt.Line2D([], [], linestyle="none", marker=SEED_MARKERS[s], markersize=6,
                   markerfacecolor=INK_SOFT, markeredgecolor=SURFACE, label=f"seed {s} (marker shape)")
        for s in SEEDS]
    figure.legend(handles=handles, loc="upper center", ncol=len(handles),
                  frameon=False, fontsize=8.5, labelcolor=INK_SOFT,
                  bbox_to_anchor=(0.5, 0.995))


def save(figure, path: Path):
    figure.savefig(path, dpi=DPI, facecolor=SURFACE, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {path}")


# ---------------------------------------------------------------- untargeted
def untargeted_series(root: Path):
    """{model: {size: {seed: (learned %, control %)}}} on the test split."""
    series = {}
    for row in read_csv(root / "resnet" / "untargeted" / "results.csv"):
        series.setdefault("resnet", {}).setdefault(int(row["patch_size"]), {})[row["seed"]] = (
            float(row["learned_asr_pct"]), float(row["random_asr_pct"]))
    for row in read_csv(root / "transfer" / "untargeted" / "results.csv"):
        if row["split"] != "test":
            continue
        series.setdefault(row["receiving_model"], {}).setdefault(
            int(row["patch_size"]), {})[row["patch_seed"]] = exact(row)[:2]
    for model, by_size in series.items():
        for size, by_seed in by_size.items():
            if sorted(by_seed) != list(SEEDS):
                raise ValueError(f"{model} {size}: seeds {sorted(by_seed)}")
    return series


def plot_untargeted(series, folder: Path):
    models = [m for m in ("resnet", "densenet", "vgg") if m in series]
    figure, panels = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.6),
                                  sharey=True, facecolor=SURFACE)
    for axes, model in zip(panels, models):
        style(axes)
        size_axis(axes)
        for index, (color, label) in enumerate(((BLUE, "learned patch"),
                                                (ORANGE, "random control"))):
            means = [statistics.mean(v[index] for v in series[model][s].values()) for s in SIZES]
            lows = [min(v[index] for v in series[model][s].values()) for s in SIZES]
            highs = [max(v[index] for v in series[model][s].values()) for s in SIZES]
            axes.fill_between(SIZES, lows, highs, color=color, alpha=0.14, linewidth=0)
            axes.plot(SIZES, means, color=color, linewidth=2, label=label, zorder=3)
            for seed in SEEDS:
                axes.scatter(SIZES, [series[model][s][seed][index] for s in SIZES],
                             marker=SEED_MARKERS[seed], s=22, color=color,
                             edgecolor=SURFACE, linewidth=1, zorder=4)
            axes.annotate(f"{means[-1]:.1f}%", (16, means[-1]), xytext=(5, 0),
                          textcoords="offset points", fontsize=8, color=INK,
                          va="center")
        axes.set_title(MODEL_LABELS[model], fontsize=10, color=INK, loc="left")
        axes.set_ylim(0, 100)
    panels[0].set_ylabel("Untargeted ASR on test (%)", fontsize=9, color=INK_SOFT)
    seed_legend(figure, extra=[
        plt.Line2D([], [], color=BLUE, linewidth=2, label="learned (seed mean)"),
        plt.Line2D([], [], color=ORANGE, linewidth=2, label="random control (seed mean)")])
    figure.text(0.5, -0.04, "Band: min-max over ResNet patch seeds 42, 43, 44. "
                "ASR over each model's own clean-correct test images.",
                ha="center", fontsize=8, color=INK_SOFT)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    save(figure, folder / "asr_vs_patch_size.png")


def transferability_table(series, folder: Path):
    rows = []
    for model in ("resnet", "densenet", "vgg"):
        for size in SIZES:
            values = series[model][size]
            gaps = [values[s][0] - values[s][1] for s in SEEDS]
            learned = statistics.mean(v[0] for v in values.values())
            control = statistics.mean(v[1] for v in values.values())
            rows.append({
                "model": model, "setting": "white_box" if model == "resnet" else "transfer",
                "patch_size": size, "learned_asr_pct_mean": learned,
                "control_asr_pct_mean": control, "gap_pp_mean": statistics.mean(gaps),
                "gap_pp_min": min(gaps), "gap_pp_max": max(gaps),
                "ratio_of_means": learned / control if control else None,
                "gap_positive_seeds": sum(g > 0 for g in gaps),
            })
    with (folder / "transferability_table.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in row.items()})
    lines = ["# Untargeted transferability table (official test split)", "",
             "Learned ASR / gap over random control, seed mean over ResNet patch "
             "seeds 42, 43, 44 (gap min .. max) / ratio of means. ResNet-18 is the "
             "white-box source, from `final_results/resnet/untargeted`.", "",
             "| Size | " + " | ".join(MODEL_LABELS[m] for m in ("resnet", "densenet", "vgg")) + " |",
             "| ---: | ---: | ---: | ---: |"]
    for size in SIZES:
        cells = []
        for model in ("resnet", "densenet", "vgg"):
            row = next(r for r in rows if r["model"] == model and r["patch_size"] == size)
            cells.append(f"{row['learned_asr_pct_mean']:.2f}% / {row['gap_pp_mean']:+.2f} "
                         f"({row['gap_pp_min']:+.2f} .. {row['gap_pp_max']:+.2f}) / "
                         f"{row['ratio_of_means']:.2f}x")
        lines.append(f"| {size}x{size} | " + " | ".join(cells) + " |")
    (folder / "transferability_table.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {folder / 'transferability_table.csv'} and .md")


# ------------------------------------------------------------------ targeted
def targeted_gaps(folder: Path):
    """{model: {(target, size): {seed: gap pp}}} on the test split."""
    gaps = {}
    for row in read_csv(folder / "results.csv"):
        if row["split"] == "test" and int(row["eligible"]):
            gaps.setdefault(row["receiving_model"], {}).setdefault(
                (int(row["target_class"]), int(row["patch_size"])), {})[row["patch_seed"]] = \
                exact(row)[2]
    return gaps


def plot_targeted_heatmap(gaps, folder: Path):
    models = sorted(gaps)
    matrices = {m: np.array([[statistics.mean(gaps[m][(t, s)].values()) for s in SIZES]
                             for t in range(10)]) for m in models}
    norm = Normalize(vmin=0, vmax=max(float(m.max()) for m in matrices.values()))
    ramp = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    figure, panels = plt.subplots(1, len(models), figsize=(4.4 * len(models), 5.0),
                                  sharey=True, facecolor=SURFACE)
    for axes, model in zip(panels, models):
        matrix = matrices[model]
        axes.imshow(np.clip(matrix, 0, None), cmap=ramp, norm=norm, aspect="auto")
        for t in range(10):
            for j in range(len(SIZES)):
                value = matrix[t, j]
                text = "0.0" if abs(value) < 0.05 else f"{value:+.1f}"
                axes.text(j, t, text, ha="center", va="center", fontsize=7.5,
                          color=SURFACE if norm(value) > 0.55 else INK)
        axes.set_xticks(range(len(SIZES)), [f"{s}x{s}" for s in SIZES])
        axes.set_yticks(range(10), CLASS_NAMES)
        axes.set_xticks(np.arange(-0.5, len(SIZES)), minor=True)
        axes.set_yticks(np.arange(-0.5, 10), minor=True)
        axes.grid(which="minor", color=SURFACE, linewidth=2)
        axes.tick_params(which="both", length=0, colors=INK_SOFT, labelsize=8.5)
        for side in axes.spines.values():
            side.set_visible(False)
        axes.set_title(MODEL_LABELS[model], fontsize=10, color=INK, loc="left")
        axes.set_xlabel("Patch size", fontsize=9, color=INK_SOFT)
    bar = figure.colorbar(plt.cm.ScalarMappable(cmap=ramp, norm=norm), ax=list(panels),
                          fraction=0.03, pad=0.03)
    bar.set_label("Gap over random control (pp), seed mean", fontsize=8.5, color=INK_SOFT)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, colors=INK_SOFT, length=0)
    figure.suptitle("Targeted transfer from ResNet-18, official test split "
                    "(mean of seeds 42, 43, 44)", fontsize=10, color=INK, x=0.45)
    save(figure, folder / "targeted_gap_heatmap.png")


def plot_targeted_seeds(gaps, folder: Path):
    models = sorted(gaps)
    figure, panels = plt.subplots(1, len(models), figsize=(4.4 * len(models), 4.4),
                                  sharey=True, sharex=True, facecolor=SURFACE)
    order = sorted(range(10), key=lambda t: -statistics.mean(
        statistics.mean(gaps[m][(t, 16)].values()) for m in models))
    for axes, model in zip(panels, models):
        style(axes)
        axes.grid(axis="y", visible=False)
        axes.grid(axis="x", color=GRID, linewidth=0.8)
        for y, target in enumerate(order):
            values = gaps[model][(target, 16)]
            axes.plot([min(values.values()), max(values.values())], [y, y],
                      color=GRID, linewidth=2, zorder=1)
            for seed in SEEDS:
                axes.scatter(values[seed], y, marker=SEED_MARKERS[seed], s=30,
                             color=MUTED, edgecolor=SURFACE, linewidth=1, zorder=3)
            mean = statistics.mean(values.values())
            axes.scatter(mean, y, marker="|", s=160, color=BLUE, linewidth=2.2, zorder=4)
        axes.set_yticks(range(10), [CLASS_NAMES[t] for t in order])
        axes.set_xlim(0, 100)
        axes.set_title(MODEL_LABELS[model], fontsize=10, color=INK, loc="left")
        axes.set_xlabel("16x16 gap over random control (pp)", fontsize=9, color=INK_SOFT)
    panels[0].invert_yaxis()  # shared y axis: invert once, easiest target on top
    seed_legend(figure, extra=[plt.Line2D([], [], linestyle="none", marker="|",
                                          markersize=11, markeredgewidth=2.2,
                                          color=BLUE, label="seed mean")])
    figure.text(0.5, -0.03, "Targets ordered by the mean over both receivers. "
                "The same target moves by up to ~50 pp between patch seeds.",
                ha="center", fontsize=8, color=INK_SOFT)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    save(figure, folder / "targeted_16x16_by_seed.png")


# ----------------------------------------------------------------- placement
def plot_placement(folder: Path):
    gaps = {}
    for row in read_csv(folder / "results.csv"):
        if row["split"] == "test":
            gaps.setdefault((int(row["patch_size"]), row["condition"], row["arm"]), {})[
                row["patch_seed"]] = exact(row)[2]
    sizes = sorted({k[0] for k in gaps})
    conditions = (("matched_fixed", "training position"), ("held_out", "unseen positions"))
    figure, panels = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.8),
                                  facecolor=SURFACE)
    width = 0.36
    for axes, size in zip(panels, sizes):
        style(axes)
        axes.axhline(0, color=INK_SOFT, linewidth=0.8, zorder=3)
        for c, (condition, _) in enumerate(conditions):
            for a, (arm, color) in enumerate((("fixed", BLUE), ("random", ORANGE))):
                values = gaps[(size, condition, arm)]
                x = c + (a - 0.5) * (width + 0.04)
                mean = statistics.mean(values.values())
                axes.bar(x, mean, width=width, color=color, edgecolor=SURFACE,
                         linewidth=2, zorder=2)
                axes.vlines(x, min(values.values()), max(values.values()),
                            color=INK_SOFT, linewidth=1.2, zorder=3)
                for seed in SEEDS:
                    axes.scatter(x, values[seed], marker=SEED_MARKERS[seed], s=26,
                                 color=INK, edgecolor=SURFACE, linewidth=1, zorder=4)
                axes.annotate(f"{mean:+.1f}", (x, max(mean, max(values.values()))),
                              xytext=(0, 8), textcoords="offset points", ha="center",
                              fontsize=8, color=INK)
        axes.set_xticks(range(len(conditions)), [label for _, label in conditions])
        axes.set_title(f"{size}x{size} patch", fontsize=10, color=INK, loc="left")
        axes.set_ylim(top=axes.get_ylim()[1] * 1.1)
    panels[0].set_ylabel("Gap over random control on test (pp)", fontsize=9, color=INK_SOFT)
    seed_legend(figure, extra=[
        plt.Rectangle((0, 0), 1, 1, color=BLUE, label="fixed-placement training"),
        plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="random-placement training")])
    figure.text(0.5, -0.04, "DenseNet-BC. Bars: mean of seeds 42, 43, 44; "
                "line: min-max; points: individual seeds.",
                ha="center", fontsize=8, color=INK_SOFT)
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    save(figure, folder / "fixed_vs_random.png")


# ---------------------------------------------------------- val versus test
def plot_val_vs_test(folder: Path, title: str):
    rows = [r for r in read_csv(folder / "validation_comparison.csv")
            if r["val_gap_pp"] and r["test_gap_pp"]]
    val = np.array([float(r["val_gap_pp"]) for r in rows])
    test = np.array([float(r["test_gap_pp"]) for r in rows])
    seeds = [r["patch_seed"] for r in rows]
    figure, axes = plt.subplots(figsize=(4.4, 4.2), facecolor=SURFACE)
    style(axes)
    axes.grid(axis="x", color=GRID, linewidth=0.8)
    low, high = min(val.min(), test.min()) - 2, max(val.max(), test.max()) + 3
    axes.plot([low, high], [low, high], color=INK_SOFT, linewidth=1, linestyle="--",
              zorder=1, label="test = validation")
    for seed in SEEDS:
        mask = np.array([s == seed for s in seeds])
        axes.scatter(val[mask], test[mask], marker=SEED_MARKERS[seed], s=26, color=BLUE,
                     alpha=0.8, edgecolor=SURFACE, linewidth=0.8, zorder=3,
                     label=f"seed {seed}")
    axes.set_xlim(low, high)
    axes.set_ylim(low, high)
    axes.set_aspect("equal")
    axes.set_xlabel("Validation gap (pp)", fontsize=9, color=INK_SOFT)
    axes.set_ylabel("Test gap (pp)", fontsize=9, color=INK_SOFT)
    diff = test - val
    axes.set_title(f"{title}\n{len(rows)} configurations, test minus validation "
                   f"{diff.mean():+.2f} pp (range {diff.min():+.2f} .. {diff.max():+.2f})",
                   fontsize=9, color=INK, loc="left")
    axes.legend(frameon=False, fontsize=8, labelcolor=INK_SOFT, loc="upper left")
    save(figure, folder / "validation_vs_test.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default="final_results")
    args = parser.parse_args(argv)
    root = Path(args.root)
    untargeted = root / "transfer" / "untargeted"
    targeted = root / "transfer" / "targeted"
    placement = root / "placement"

    series = untargeted_series(root)
    plot_untargeted(series, untargeted)
    transferability_table(series, untargeted)
    gaps = targeted_gaps(targeted)
    plot_targeted_heatmap(gaps, targeted)
    plot_targeted_seeds(gaps, targeted)
    plot_placement(placement)
    plot_val_vs_test(untargeted, "Untargeted transfer")
    plot_val_vs_test(targeted, "Targeted transfer")
    plot_val_vs_test(placement, "Placement extension")
    return 0


if __name__ == "__main__":
    sys.exit(main())
