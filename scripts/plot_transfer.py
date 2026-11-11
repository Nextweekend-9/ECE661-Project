"""Figures and tables for the cross-model transfer results.

Produces the two deliverables the proposal names in section 6, an "ASR
versus patch size curve" and "a transferability table", from the JSON files
written by scripts/transfer_eval.py.

Design decisions worth stating, because they affect how the figure reads:

  - The learned patch and its random control are drawn as two series in the
    SAME panel, one panel per receiving model. The control is the occlusion
    baseline, so the quantity a reader should take away is the vertical gap
    between the two lines, not the height of the learned line. Putting them
    in separate panels would hide exactly that.

  - The x axis is log-scaled over the measured sizes 3, 5, 7 and 16. Linear
    spacing crams 3/5/7 into the left quarter of the panel, which is where
    the "no transfer at small sizes" result lives. The axis is labelled as
    log so the compression is not silently misread as a rate.

  - Only the 16x16 endpoints are labelled directly. Numbering every point
    duplicates the table and crowds the small-size region.

Run from the repository root:

    python -m scripts.plot_transfer \
        --results results/transfer/densenet-from-resnet.json \
                  results/transfer/vgg-from-resnet.json \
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
from matplotlib.ticker import FixedLocator, FuncFormatter

# Categorical slots 1 and 2 of the validated reference palette. Checked with
# the palette validator at --pairs all: CVD worst-pair dE 24.7, normal-vision
# 33.6, both well clear of the 8 / 15 floors, and both above 3:1 on the
# light surface.
LEARNED = "#2a78d6"
CONTROL = "#eb6834"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SOFT = "#52514e"

MODEL_LABELS = {
    "densenet": "DenseNet-BC",
    "vgg": "VGG16-BN",
    "resnet": "ResNet-18 (source)",
}


def load_results(paths):
    records = []
    for path in paths:
        payload = json.loads(Path(path).read_text())
        # Refuse a targeted run. artifacts/transfer/ now holds both attack
        # types, so the obvious `--results artifacts/transfer/*.json` would
        # otherwise fold 80 targeted rows into this figure and its table
        # silently -- 92 rows where 12 belong, with incompatible
        # denominators, and nothing in the output to show it happened.
        if payload.get("attack_type") == "targeted":
            raise ValueError(
                f"{path} is a targeted run; use scripts/plot_targeted_transfer.py. "
                "The two attack types have different ASR denominators and must "
                "not share a figure."
            )
        records.append(payload)
    # Source model first if present, then alphabetical, so the white-box
    # reference row reads as the leftmost panel.
    records.sort(key=lambda p: (p["setting"] != "white_box_source",
                                p["receiving_model"]))
    return records


def style_axes(axes):
    axes.set_facecolor(SURFACE)
    axes.grid(True, which="major", color="#e4e3df", linewidth=0.8, zorder=0)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color("#c9c8c3")
        axes.spines[side].set_linewidth(0.8)
    axes.tick_params(colors=INK_SOFT, labelsize=9, length=3, width=0.8)


def plot_curves(records, output_dir: Path):
    sizes = [entry["patch_size"] for entry in records[0]["results"]]
    figure, panels = plt.subplots(
        1, len(records), figsize=(4.1 * len(records), 3.9),
        sharey=True, facecolor=SURFACE,
    )
    if len(records) == 1:
        panels = [panels]

    highest = 0.0
    for payload in records:
        for entry in payload["results"]:
            for key in ("learned_patch_asr", "random_patch_asr"):
                rate = entry[key]["rate"]
                if rate is not None:
                    highest = max(highest, rate)
    top = min(1.0, highest * 1.18 + 0.02)

    for axes, payload in zip(panels, records):
        style_axes(axes)
        entries = payload["results"]
        x = [entry["patch_size"] for entry in entries]
        series = {
            "Learned patch": (LEARNED, [e["learned_patch_asr"]["rate"] for e in entries]),
            "Random patch (occlusion control)":
                (CONTROL, [e["random_patch_asr"]["rate"] for e in entries]),
        }
        for label, (color, values) in series.items():
            axes.plot(x, values, color=color, linewidth=2.0, marker="o",
                      markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.6,
                      label=label, zorder=3, clip_on=False)
            # Direct-label the largest size only.
            if values[-1] is not None:
                axes.annotate(
                    f"{values[-1] * 100:.1f}%", (x[-1], values[-1]),
                    textcoords="offset points", xytext=(-6, 9),
                    ha="right", fontsize=9, color=INK, zorder=4,
                )

        name = MODEL_LABELS.get(payload["receiving_model"], payload["receiving_model"])
        # Kept to one short line: the panel title is already two lines tall
        # and a longer subtitle collides with the direct label at 16x16.
        setting = ("white-box (patches trained here)"
                   if payload["setting"] == "white_box_source" else "transfer")
        clean = payload["results"][0]["clean_accuracy"]
        axes.set_title(f"{name}\n{setting}", fontsize=10.5, color=INK, pad=8)
        axes.set_xscale("log")
        axes.xaxis.set_major_locator(FixedLocator(sizes))
        axes.xaxis.set_minor_locator(FixedLocator([]))
        axes.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
        axes.set_xlabel("Patch size (px, log scale)", fontsize=9.5, color=INK_SOFT)
        axes.set_ylim(0, top)
        axes.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
        # Spell out both counts. The clean-accuracy denominator is every
        # validation image; the ASR denominator is only the clean-correct
        # ones, and conflating the two misstates the sample size.
        axes.text(
            0.5, -0.30,
            f"clean accuracy {clean['rate'] * 100:.2f}% "
            f"({clean['successes']}/{clean['total']})   "
            f"ASR denominator n={clean['successes']}",
            transform=axes.transAxes, ha="center", fontsize=8.5, color=INK_SOFT,
        )

    panels[0].set_ylabel("Untargeted ASR", fontsize=9.5, color=INK_SOFT)
    panels[0].legend(
        frameon=False, fontsize=9, loc="upper left", labelcolor=INK_SOFT,
        handlelength=1.8,
    )
    figure.suptitle(
        "Universal patches optimized on ResNet-18, applied without target-model optimization",
        fontsize=11, color=INK, y=1.0,
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.97))

    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in ((".pdf", {}), (".png", {"dpi": 300})):
        path = output_dir / f"transfer-asr-vs-size{suffix}"
        figure.savefig(path, facecolor=SURFACE, bbox_inches="tight", **kwargs)
        print(f"wrote {path}")
    plt.close(figure)


HEADER = [
    "receiving_model", "setting", "clean_accuracy", "clean_correct",
    "patch_size", "location", "learned_asr", "learned_count",
    "random_asr", "random_count", "gap_pp", "ratio_to_control",
]


def table_rows(records):
    for payload in records:
        for entry in payload["results"]:
            clean = entry["clean_accuracy"]
            learned = entry["learned_patch_asr"]
            control = entry["random_patch_asr"]
            gap = (
                (learned["rate"] - control["rate"]) * 100
                if learned["rate"] is not None and control["rate"] is not None
                else None
            )
            # Both summaries, because each fails where the other works. The pp
            # gap subtracts the control's level but keeps the model's baseline
            # sensitivity to occlusion, and those baselines differ by 2-3x
            # across these three models, so the gap is misleading when read
            # ACROSS models. The ratio removes that but is unstable when both
            # terms are small (tens of images at 3x3 and 5x5). Reports should
            # name which one they quote.
            ratio = (
                learned["rate"] / control["rate"]
                if learned["rate"] is not None and control["rate"]
                else None
            )
            yield {
                "receiving_model": MODEL_LABELS.get(
                    payload["receiving_model"], payload["receiving_model"]),
                "setting": payload["setting"],
                "clean_accuracy": f"{clean['rate']:.4f}",
                "clean_correct": f"{clean['successes']}/{clean['total']}",
                "patch_size": entry["patch_size"],
                "location": f"({entry['location'][0]},{entry['location'][1]})",
                "learned_asr": "n/a" if learned["rate"] is None else f"{learned['rate']:.4f}",
                "learned_count": f"{learned['successes']}/{learned['total']}",
                "random_asr": "n/a" if control["rate"] is None else f"{control['rate']:.4f}",
                "random_count": f"{control['successes']}/{control['total']}",
                "gap_pp": "n/a" if gap is None else f"{gap:+.2f}",
                "ratio_to_control": "n/a" if ratio is None else f"{ratio:.2f}",
            }


def write_tables(records, output_dir: Path):
    rows = list(table_rows(records))
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "transfer-table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADER)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {csv_path}")

    lines = [
        "# Transferability of ResNet-18 universal untargeted patches",
        "",
        "Every rate is reported with its explicit numerator and denominator. The",
        "denominator is the receiving model's own clean-correct validation images,",
        "recomputed per model as the protocol requires; it is not shared across rows.",
        "The random-patch column is a same-size, same-location occlusion control, not",
        "an attack, so the informative quantity is the gap between the two.",
        "",
        "Two summaries of that gap are given. Use the percentage-point gap to",
        "compare sizes WITHIN one model. Use the ratio to control to compare",
        "ACROSS models: the three differ in baseline occlusion sensitivity by a",
        "factor of two to three (visible in the random-ASR column), which the",
        "subtraction does not cancel but the quotient does. The ratio is in turn",
        "unstable at 3x3 and 5x5, where both terms are tens of images.",
        "",
        "| Receiving model | Setting | Clean acc. | Size | Location | Learned ASR | Random ASR | Gap | Ratio |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['receiving_model']} | {row['setting']} | "
            f"{row['clean_accuracy']} ({row['clean_correct']}) | {row['patch_size']} | "
            f"{row['location']} | {row['learned_asr']} ({row['learned_count']}) | "
            f"{row['random_asr']} ({row['random_count']}) | {row['gap_pp']} pp | "
            f"{row['ratio_to_control']}x |"
        )
    lines.append("")
    markdown_path = output_dir / "transfer-table.md"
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
    plot_curves(records, output_dir)
    write_tables(records, output_dir)

    if not any(p["setting"] == "white_box_source" for p in records):
        print(
            "\nNote: no white-box row is present. Without the source model's own\n"
            "ASR there is no reference for how much the attack loses in transfer,\n"
            "so these numbers show that transfer is weak or strong but not how\n"
            "much weaker than the attack was at its origin."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
