"""Re-score untargeted transfer on the images all three models get right.

The proposal fixes the primary denominator as the evaluated model's own
clean-correct images, and `docs/transfer-results.md` reports it that way:
4,768 for ResNet, 4,746 for DenseNet, 4,699 for VGG. It then adds

    comparisons across models will additionally use a common clean-correct
    subset when appropriate

and that had never been done, because the per-image predictions were not
saved. They are now, so this is a post-hoc computation over three .npz
files with no model to run.

Why it matters here specifically. The headline cross-model claim is that
VGG is the more fragile receiver. On the per-model denominators that claim
rests on three ASRs measured on three DIFFERENT image sets, so part of any
difference could be that the sets differ in difficulty rather than that the
models differ in robustness -- an image VGG gets wrong is excluded from
VGG's denominator but may sit inside DenseNet's. Scoring every model on the
intersection removes that confound entirely: same images, same patch, same
placement, only the model changes.

This does not replace the reported numbers. The intersection is a biased
sample -- it over-represents easy images, since every image in it is one all
three models classify correctly -- so absolute ASRs on it run lower than the
headline figures. It answers one question only: does the ORDERING between
models survive when the image set is held fixed?

Run from the repository root:

    python -m scripts.common_subset_transfer --predictions \
        artifacts/transfer/predictions/resnet-white-box.npz \
        artifacts/transfer/predictions/densenet-from-resnet.npz \
        artifacts/transfer/predictions/vgg-from-resnet.npz
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from evaluation.records import load_predictions

MODEL_LABELS = {"densenet": "DenseNet-BC", "vgg": "VGG16-BN", "resnet": "ResNet-18"}


def load_runs(paths):
    """Load runs and refuse any set that cannot be compared image by image."""
    if len(paths) < 2:
        raise ValueError("a common subset needs at least two models")

    runs = []
    for path in paths:
        labels, clean, cases, provenance = load_predictions(path)
        runs.append({"path": str(path), "labels": labels, "clean": clean,
                     "cases": cases, "provenance": provenance})

    # Alignment is the whole basis of this analysis: index i must be the same
    # image in every file. Identical label vectors is the available check,
    # and it would catch a different split, a different ordering, or a
    # shuffled loader.
    reference = runs[0]
    for run in runs[1:]:
        if not np.array_equal(run["labels"], reference["labels"]):
            raise ValueError(
                f"{run['path']} has different labels from {reference['path']}; "
                "the runs are not aligned image by image and no common subset "
                "is meaningful"
            )

    splits = {r["provenance"].get("split_content_sha256") for r in runs}
    if len(splits) > 1:
        raise ValueError(f"the runs used different splits: {splits}")

    models = [r["provenance"].get("receiving_model") for r in runs]
    if len(set(models)) != len(models):
        raise ValueError(f"two runs are from the same model ({models})")

    shared = set.intersection(*(set(r["cases"]) for r in runs))
    if not shared:
        raise ValueError("the runs share no evaluated configuration")
    return runs, sorted(shared)


def common_mask(runs):
    """Images every model classifies correctly without a patch."""
    mask = runs[0]["clean"] == runs[0]["labels"]
    for run in runs[1:]:
        mask = mask & (run["clean"] == run["labels"])
    return mask


def score(run, case, mask):
    """Untargeted successes and total for one model on one image subset."""
    labels = run["labels"]
    successes = int(((run["cases"][case] != labels) & mask).sum())
    return successes, int(mask.sum())


def rows(runs, cases):
    mask = common_mask(runs)
    for case in cases:
        if not case.startswith("size-"):
            continue
        size = int(case.split("-")[1])
        kind = case.rsplit("-", 1)[1]
        for run in runs:
            model = run["provenance"]["receiving_model"]
            own = (run["clean"] == run["labels"])
            s_common, n_common = score(run, case, mask)
            s_own, n_own = score(run, case, own)
            yield {
                "model": MODEL_LABELS.get(model, model),
                "patch_size": size,
                "patch": kind,
                "common_successes": s_common,
                "common_total": n_common,
                "common_asr": s_common / n_common if n_common else None,
                "own_successes": s_own,
                "own_total": n_own,
                "own_asr": s_own / n_own if n_own else None,
            }


def report(runs, cases):
    mask = common_mask(runs)
    print("Common clean-correct subset")
    for run in runs:
        model = run["provenance"]["receiving_model"]
        own = int((run["clean"] == run["labels"]).sum())
        print(f"  {MODEL_LABELS.get(model, model):<14} own clean-correct {own}")
    print(f"  {'intersection':<14} {int(mask.sum())} images "
          f"({mask.mean() * 100:.1f}% of {len(mask)})\n")

    table = list(rows(runs, cases))
    sizes = sorted({r["patch_size"] for r in table})
    models = [MODEL_LABELS.get(r["provenance"]["receiving_model"],
                               r["provenance"]["receiving_model"]) for r in runs]

    header = f"{'size':>5}  " + "  ".join(f"{m:>26}" for m in models)
    print("Gap over the occlusion control, in percentage points.")
    print("Each cell: on the common subset | on the model's own denominator\n")
    print(header)
    print("-" * len(header))
    for size in sizes:
        cells = []
        for model in models:
            learned = next(r for r in table if r["model"] == model
                           and r["patch_size"] == size and r["patch"] == "learned")
            control = next(r for r in table if r["model"] == model
                           and r["patch_size"] == size and r["patch"] == "control")
            common = (learned["common_asr"] - control["common_asr"]) * 100
            own = (learned["own_asr"] - control["own_asr"]) * 100
            cells.append(f"{common:>+11.2f} |{own:>+11.2f}")
        print(f"{size:>5}  " + "  ".join(f"{c:>26}" for c in cells))

    print("\nRatio of learned ASR to its own control, on the common subset:\n")
    print(header)
    print("-" * len(header))
    for size in sizes:
        cells = []
        for model in models:
            learned = next(r for r in table if r["model"] == model
                           and r["patch_size"] == size and r["patch"] == "learned")
            control = next(r for r in table if r["model"] == model
                           and r["patch_size"] == size and r["patch"] == "control")
            common = (learned["common_asr"] / control["common_asr"]
                      if control["common_asr"] else float("nan"))
            own = (learned["own_asr"] / control["own_asr"]
                   if control["own_asr"] else float("nan"))
            cells.append(f"{common:>11.2f}x|{own:>10.2f}x")
        print(f"{size:>5}  " + "  ".join(f"{c:>26}" for c in cells))
    return table


HEADER = ["model", "patch_size", "patch", "common_successes", "common_total",
          "common_asr", "own_successes", "own_total", "own_asr"]


def write_table(table, output: Path):
    """Write the table, rates rounded but counts exact.

    The counts are the authoritative columns. A rate rounded to four
    decimals cannot reproduce a gap to two: recomputing the ResNet 5x5 gap
    from the rounded ASRs gives +0.73 pp where the exact value is +0.72.
    Anyone checking this table should subtract the counts and divide by the
    denominator, which is why both are present on every row.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADER)
        writer.writeheader()
        for row in table:
            writer.writerow({
                **{k: row[k] for k in HEADER if not k.endswith("_asr")},
                # Six decimals: enough that a gap recomputed from these
                # rounds to the same two decimals as one computed from the
                # counts, for denominators of this size.
                "common_asr": "n/a" if row["common_asr"] is None else f"{row['common_asr']:.6f}",
                "own_asr": "n/a" if row["own_asr"] is None else f"{row['own_asr']:.6f}",
            })
    print(f"\nwrote {output}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--predictions", nargs="+", required=True)
    parser.add_argument("--output", default="figures/common-subset-table.csv")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    runs, cases = load_runs(args.predictions)
    table = report(runs, cases)
    write_table(table, Path(args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
