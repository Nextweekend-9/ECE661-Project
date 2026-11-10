"""Figures and tables for targeted cross-model transfer.

Form choice, and why a heatmap rather than curves:

  The targeted results are a 10x4 grid per receiving model (ten target
  classes, four patch sizes) and the two things a reader must take away are
  structural, not trend-shaped: the effect is confined to one row of the
  grid (16x16), and within that row it varies by roughly a factor of eight
  across target classes. Eighty overlapping lines would hide both. A grid of
  magnitudes is what the data is, so a grid is what it gets.

  Every cell is labelled. On a line chart numbering every point duplicates
  the table, but on a heatmap the cell label IS the readout and it makes the
  colour encoding auditable rather than decorative.

  The colour ramp is the sequential blue ramp, light to dark, because the
  encoded quantity is magnitude. A handful of cells are slightly NEGATIVE
  (the learned patch did marginally worse than its occlusion control, which
  at those sizes is noise). They are drawn at the lightest step and keep
  their printed minus sign, rather than being clipped silently.

  One colour scale is shared by both panels so that DenseNet and VGG cells
  are comparable by eye; per-panel scales would make the weaker model look
  as strong as the stronger one.

The plotted quantity is the GAP, learned ASR minus its matched random-patch
control, in percentage points. For targeted attacks the control is usually
near zero, but not always: a random 16x16 patch pushes a sixth of the
validation set to "bird" on DenseNet, so the raw learned ASR would overstate
those cells.

Run from the repository root:

    python -m scripts.plot_targeted_transfer \
        --results artifacts/transfer/densenet-targeted-from-resnet.json \
                  artifacts/transfer/vgg-targeted-from-resnet.json \
        --output-dir figures
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize

# Sequential blue ramp, steps 100..700 of the validated reference palette.
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
MUTED = "#898781"

CLASS_NAMES = ("airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck")
MODEL_LABELS = {"densenet": "DenseNet-BC", "vgg": "VGG16-BN", "resnet": "ResNet-18"}


def load_results(paths):
    records = [json.loads(Path(p).read_text()) for p in paths]
    for payload in records:
        if payload.get("attack_type") != "targeted":
            raise ValueError(f"{payload.get('receiving_model')} is not a targeted run")
    records.sort(key=lambda p: p["receiving_model"])
    return records


def grid(payload):
    """Return (sizes, targets, gap matrix) with gaps in percentage points."""
    sizes = sorted({row["patch_size"] for row in payload["results"]})
    targets = sorted({row["target_class"] for row in payload["results"]})
    matrix = np.full((len(targets), len(sizes)), np.nan)
    for row in payload["results"]:
        learned = row["learned_patch_asr"]["rate"]
        control = row["random_patch_asr"]["rate"]
        if learned is None or control is None:
            continue
        matrix[targets.index(row["target_class"]),
               sizes.index(row["patch_size"])] = (learned - control) * 100
    return sizes, targets, matrix


def plot_heatmaps(records, output_dir: Path):
    grids = [grid(payload) for payload in records]
    highest = max(float(np.nanmax(matrix)) for _, _, matrix in grids)
    ramp = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    # Anchored at zero: the ramp encodes magnitude above the control, so a
    # cell at the control level must read as the lightest step.
    norm = Normalize(vmin=0.0, vmax=highest)

    figure, panels = plt.subplots(
        1, len(records), figsize=(4.6 * len(records), 5.4), facecolor=SURFACE,
        sharey=True,
    )
    if len(records) == 1:
        panels = [panels]

    for axes, payload, (sizes, targets, matrix) in zip(panels, records, grids):
        axes.set_facecolor(SURFACE)
        axes.imshow(np.clip(matrix, 0.0, None), cmap=ramp, norm=norm,
                    aspect="auto", origin="upper")
        axes.set_xticks(range(len(sizes)), [str(s) for s in sizes])
        axes.set_yticks(range(len(targets)),
                        [f"{t}  {CLASS_NAMES[t]}" for t in targets])
        axes.set_xlabel("Patch size (px)", fontsize=9.5, color=INK_SOFT, labelpad=2)
        axes.tick_params(colors=INK_SOFT, labelsize=9, length=0)
        for side in axes.spines.values():
            side.set_visible(False)
        # A 2px surface gap between cells, the mark spec for adjacent fills.
        axes.set_xticks(np.arange(-0.5, len(sizes), 1), minor=True)
        axes.set_yticks(np.arange(-0.5, len(targets), 1), minor=True)
        axes.grid(which="minor", color=SURFACE, linewidth=2)
        axes.tick_params(which="minor", length=0)

        for row in range(len(targets)):
            for column in range(len(sizes)):
                value = matrix[row, column]
                if np.isnan(value):
                    continue
                # White ink only where the fill is dark enough to carry it.
                dark = value >= highest * 0.55
                axes.text(column, row, f"{value:+.1f}", ha="center", va="center",
                          fontsize=8.5, color="#ffffff" if dark else INK)

        name = MODEL_LABELS.get(payload["receiving_model"], payload["receiving_model"])
        clean = payload["results"][0]["clean_accuracy"]
        axes.set_title(f"{name}\ntransfer", fontsize=10.5, color=INK, pad=8)
        axes.text(0.5, -0.115,
                  f"clean accuracy {clean['rate'] * 100:.2f}% "
                  f"({clean['successes']}/{clean['total']})",
                  transform=axes.transAxes, ha="center", fontsize=8.5, color=INK_SOFT)

    panels[0].set_ylabel("Target class", fontsize=9.5, color=INK_SOFT)
    mappable = plt.cm.ScalarMappable(cmap=ramp, norm=norm)
    bar = figure.colorbar(mappable, ax=panels, fraction=0.035, pad=0.03)
    bar.set_label("Targeted ASR above the occlusion control (pp)",
                  fontsize=9, color=INK_SOFT)
    bar.ax.tick_params(colors=INK_SOFT, labelsize=8.5, length=3)
    bar.outline.set_visible(False)

    figure.suptitle(
        "Targeted patches optimized on ResNet-18, applied without target-model optimization",
        fontsize=11, color=INK, y=0.98,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in ((".pdf", {}), (".png", {"dpi": 300})):
        path = output_dir / f"targeted-transfer-heatmap{suffix}"
        figure.savefig(path, facecolor=SURFACE, bbox_inches="tight", **kwargs)
        print(f"wrote {path}")
    plt.close(figure)


HEADER = ["receiving_model", "clean_accuracy", "clean_correct", "patch_size",
          "target_class", "target_name", "eligible", "learned_asr",
          "learned_count", "random_asr", "random_count", "gap_pp",
          "source_white_box_asr"]


def table_rows(records):
    for payload in records:
        for row in payload["results"]:
            clean = row["clean_accuracy"]
            learned = row["learned_patch_asr"]
            control = row["random_patch_asr"]
            gap = (
                (learned["rate"] - control["rate"]) * 100
                if learned["rate"] is not None and control["rate"] is not None
                else None
            )
            white_box = row.get("source_white_box_asr")
            yield {
                "receiving_model": MODEL_LABELS.get(
                    payload["receiving_model"], payload["receiving_model"]),
                "clean_accuracy": f"{clean['rate']:.4f}",
                "clean_correct": f"{clean['successes']}/{clean['total']}",
                "patch_size": row["patch_size"],
                "target_class": row["target_class"],
                "target_name": CLASS_NAMES[row["target_class"]],
                "eligible": learned["total"],
                "learned_asr": "n/a" if learned["rate"] is None else f"{learned['rate']:.4f}",
                "learned_count": f"{learned['successes']}/{learned['total']}",
                "random_asr": "n/a" if control["rate"] is None else f"{control['rate']:.4f}",
                "random_count": f"{control['successes']}/{control['total']}",
                "gap_pp": "n/a" if gap is None else f"{gap:+.2f}",
                "source_white_box_asr": ("n/a" if white_box is None
                                         else f"{white_box:.4f}"),
            }


def write_tables(records, output_dir: Path):
    rows = list(table_rows(records))
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "targeted-transfer-table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADER)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {csv_path}")

    # The full grid is eighty rows, too long to paste into a report. The
    # markdown table carries only 16x16, the one size where the attack is
    # not indistinguishable from its control; the CSV carries everything.
    big = [row for row in rows if int(row["patch_size"]) == 16]
    lines = [
        "# Targeted transfer of ResNet-18 universal patches (16x16)",
        "",
        "Only the 16x16 rows appear here. At 3x3, 5x5 and 7x7 every gap over the",
        "occlusion control is under 2 pp on both receiving models, so those sizes",
        "are reported as ineffective rather than tabulated; the full eighty-row",
        "grid is in `targeted-transfer-table.csv`.",
        "",
        "The denominator excludes clean-correct images whose true label already",
        "equals the target, so it differs per target class and is printed with",
        "every rate. `source_white_box_asr` is the value recorded in the patch",
        "manifest by the patches' author, not re-measured here.",
        "",
        "| Receiving model | Target | Learned ASR | Random ASR | Gap | White-box ASR |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in big:
        lines.append(
            f"| {row['receiving_model']} | {row['target_class']} {row['target_name']} | "
            f"{row['learned_asr']} ({row['learned_count']}) | "
            f"{row['random_asr']} ({row['random_count']}) | {row['gap_pp']} pp | "
            f"{row['source_white_box_asr']} |"
        )
    lines.append("")
    markdown_path = output_dir / "targeted-transfer-table.md"
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {markdown_path}")
    return rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--output-dir", default="figures")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    records = load_results(args.results)
    output_dir = Path(args.output_dir)
    plot_heatmaps(records, output_dir)
    write_tables(records, output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
