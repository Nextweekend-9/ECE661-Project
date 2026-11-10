"""Figure and table for the placement extension.

Form choice:

  Four numbers per patch size, arranged as two training arms crossed with
  two evaluation conditions. That is small, categorical and comparative, so
  grouped bars on a zero baseline, one panel per size. A line chart would
  imply a trend between "matched fixed" and "held out", which are two
  settings rather than two points on a scale.

  The plotted quantity is the GAP, learned ASR minus its matched occlusion
  control, in percentage points. At these sizes the control is large (a
  random 16x16 patch already flips a fifth of the validation set), so the
  raw learned ASR would say more about occlusion than about the patch. The
  control level is printed under each condition rather than drawn, because
  it is shared by both arms within a condition and drawing it twice would
  suggest otherwise.

  The baseline is zero and bars may fall below it. One does: a fixed-trained
  7x7 patch is slightly WORSE than random noise at positions it never saw.
  Clipping that to zero would erase the experiment's sharpest finding.

Colour is identity, not magnitude: two training arms, categorical slots 1
and 2 of the validated reference palette (validated at --pairs all: CVD
worst-pair dE 24.7, normal vision 33.6, both above 3:1 on the light
surface). Both arms are also direct-labelled, so identity never rests on
colour alone.

Run from the repository root:

    python -m scripts.plot_placement \
        --results artifacts/placement/densenet-placement.json \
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

FIXED_ARM = "#2a78d6"
RANDOM_ARM = "#eb6834"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SOFT = "#52514e"

ARM_LABELS = {"fixed_arm": "Fixed-placement training",
              "random_arm": "Random-placement training"}
ARM_COLORS = {"fixed_arm": FIXED_ARM, "random_arm": RANDOM_ARM}
CONDITION_LABELS = {"matched_fixed": "Training position",
                    "held_out": "Unseen positions"}
MODEL_LABELS = {"densenet": "DenseNet-BC", "vgg": "VGG16-BN", "resnet": "ResNet-18"}


def load_results(path):
    payload = json.loads(Path(path).read_text())
    if payload.get("experiment") != "placement_extension":
        raise ValueError(f"{path} is not a placement-extension run")
    if not payload["optimization"].get("shared_by_both_arms"):
        raise ValueError(
            "the two arms did not share one optimization budget, so the "
            "comparison confounds placement with training effort"
        )
    return payload


def style_axes(axes):
    axes.set_facecolor(SURFACE)
    axes.grid(True, axis="y", color="#e1e0d9", linewidth=0.8, zorder=0)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color("#c3c2b7")
        axes.spines[side].set_linewidth(0.8)
    axes.tick_params(colors=INK_SOFT, labelsize=9, length=3, width=0.8)


def plot_bars(payload, output_dir: Path):
    sizes = sorted({row["patch_size"] for row in payload["results"]})
    conditions = ["matched_fixed", "held_out"]
    by_key = {(row["patch_size"], row["condition"]): row for row in payload["results"]}

    # Per-panel y scales, NOT a shared one. The two sizes differ by more
    # than an order of magnitude, so a shared scale flattens the 7x7 panel
    # into four invisible bars and hides the sign change that is the whole
    # point of that panel. The comparison the figure exists to support is
    # within a panel (arm versus arm), never across panels, and each panel
    # carries its own labelled axis so the scales are not mistaken.
    figure, panels = plt.subplots(
        1, len(sizes), figsize=(5.2 * len(sizes), 4.4), facecolor=SURFACE)
    if len(sizes) == 1:
        panels = [panels]

    width = 0.33
    for axes, size in zip(panels, sizes):
        style_axes(axes)
        centres = np.arange(len(conditions))
        for offset, arm in ((-width / 2 - 0.015, "fixed_arm"),
                            (width / 2 + 0.015, "random_arm")):
            values = [by_key[(size, c)][arm]["gap_pp"] for c in conditions]
            bars = axes.bar(centres + offset, values, width,
                            color=ARM_COLORS[arm], label=ARM_LABELS[arm],
                            zorder=3, linewidth=0)
            for rect, value in zip(bars, values):
                above = value >= 0
                axes.annotate(
                    f"{value:+.2f}", (rect.get_x() + rect.get_width() / 2, value),
                    textcoords="offset points", xytext=(0, 4 if above else -12),
                    ha="center", fontsize=9, color=INK, zorder=4,
                )
        axes.axhline(0, color="#c3c2b7", linewidth=1.0, zorder=2)

        # The control sits in the tick label rather than in a separate note:
        # it belongs to the condition, is shared by both arms within it, and
        # a floating caption would leave that association to be guessed.
        labels = []
        for condition in conditions:
            control = by_key[(size, condition)]["fixed_arm"]["control"]
            labels.append(f"{CONDITION_LABELS[condition]}\n"
                          f"occlusion control {control['rate'] * 100:.2f}%")
        axes.set_xticks(centres, labels, fontsize=9)

        panel_gaps = [by_key[(size, c)][arm]["gap_pp"]
                      for c in conditions for arm in ("fixed_arm", "random_arm")]
        span = max(panel_gaps) - min(0.0, min(panel_gaps))
        axes.set_ylim(min(0.0, min(panel_gaps)) - span * 0.14,
                      max(panel_gaps) + span * 0.20)
        axes.set_title(f"{size}x{size} patch", fontsize=10.5, color=INK, pad=10)
        axes.set_ylabel("ASR above the occlusion control (pp)",
                        fontsize=9, color=INK_SOFT)

    panels[0].legend(frameon=False, fontsize=9, loc="upper left",
                     labelcolor=INK_SOFT, handlelength=1.4)

    model = MODEL_LABELS.get(payload["model"], payload["model"])
    budget = payload["optimization"]
    figure.suptitle(
        f"Fixed versus randomized placement training on {model}\n"
        f"one shared budget: {budget['steps']} steps, lr {budget['learning_rate']}, "
        f"batch {budget['batch_size']}, seed {budget['seed']}",
        fontsize=11, color=INK, y=1.02,
    )
    figure.tight_layout(rect=(0, 0.02, 1, 0.97))

    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in ((".pdf", {}), (".png", {"dpi": 300})):
        path = output_dir / f"placement-fixed-vs-random{suffix}"
        figure.savefig(path, facecolor=SURFACE, bbox_inches="tight", **kwargs)
        print(f"wrote {path}")
    plt.close(figure)


HEADER = ["model", "patch_size", "condition", "training_arm", "clean_accuracy",
          "learned_asr", "learned_count", "control_asr", "control_count",
          "gap_pp", "held_out_limit", "valid_limit"]


def table_rows(payload):
    model = MODEL_LABELS.get(payload["model"], payload["model"])
    for row in payload["results"]:
        for arm in ("fixed_arm", "random_arm"):
            data = row[arm]
            learned, control = data["learned"], data["control"]
            yield {
                "model": model,
                "patch_size": row["patch_size"],
                "condition": row["condition"],
                "training_arm": ARM_LABELS[arm],
                "clean_accuracy": f"{row['clean_accuracy']['rate']:.4f}",
                "learned_asr": f"{learned['rate']:.4f}",
                "learned_count": f"{learned['successes']}/{learned['total']}",
                "control_asr": f"{control['rate']:.4f}",
                "control_count": f"{control['successes']}/{control['total']}",
                "gap_pp": ("n/a" if data["gap_pp"] is None
                           else f"{data['gap_pp']:+.2f}"),
                "held_out_limit": row["held_out_limit"],
                "valid_limit": row["valid_limit"],
            }


def write_tables(payload, output_dir: Path):
    rows = list(table_rows(payload))
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "placement-table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADER)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {csv_path}")

    budget = payload["optimization"]
    lines = [
        "# Fixed versus randomized placement training",
        "",
        f"Both arms share one optimization budget ({budget['steps']} steps, Adam, "
        f"lr {budget['learning_rate']}, batch {budget['batch_size']}, "
        f"seed {budget['seed']}) and one training-row sequence, so a difference "
        "between them is attributable to the placement policy.",
        "",
        "A block of placement positions was withheld from BOTH arms during "
        "training, which is what makes \"positions neither arm saw\" true of the "
        "randomized arm as well as the fixed one.",
        "",
        "The control column is the unchanged patch initialization at the same "
        "size and positions. The gap is the informative quantity.",
        "",
        "| Size | Evaluated at | Training arm | Learned ASR | Control | Gap |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['patch_size']} | {CONDITION_LABELS[row['condition']]} | "
            f"{row['training_arm']} | {row['learned_asr']} ({row['learned_count']}) | "
            f"{row['control_asr']} ({row['control_count']}) | {row['gap_pp']} pp |"
        )
    lines.append("")
    markdown_path = output_dir / "placement-table.md"
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {markdown_path}")
    return rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", required=True)
    parser.add_argument("--output-dir", default="figures")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    payload = load_results(args.results)
    output_dir = Path(args.output_dir)
    plot_bars(payload, output_dir)
    write_tables(payload, output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
