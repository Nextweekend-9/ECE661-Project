"""Aggregate placement-extension runs across patch-initialization seeds.

Why this exists: the proposal commits to repeating selected configurations
across patch initialization seeds "to assess variability", and one cell in
the single-seed result needs it badly. At 7x7 on unseen positions the
fixed-placement arm scored -0.44 pp -- nominally *worse* than random noise
of the same size in the same place, which is the sharpest claim the
extension makes. That is 21 images out of 4,746, against a binomial
sampling noise of roughly the same magnitude (~1.1 sd), so one run cannot
tell "reliably worse than the control" from "indistinguishable from it".

What it reports, per (size, condition, arm): the mean gap, the range across
seeds, and -- for cells whose mean is near zero -- whether every seed agrees
on the SIGN. Sign agreement is the thing that licenses the strong wording;
a cell that flips sign between seeds is zero, however large any single
run's magnitude looks.

The spread across seeds here is run-to-run variability of the whole
pipeline (patch initialization, placement draws, and data order all follow
--seed), which is a superset of patch-initialization variability alone. It
is the quantity the report should quote, and it is strictly larger than the
binomial floor, so treat it as the real uncertainty.

Run from the repository root:

    python -m scripts.aggregate_placement_seeds \
        --results artifacts/placement/densenet-placement.json \
                  artifacts/placement/densenet-placement-seed43.json \
                  artifacts/placement/densenet-placement-seed44.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

ARMS = ("fixed_arm", "random_arm")
CONDITION_LABELS = {"matched_fixed": "training position",
                    "held_out": "unseen positions"}


def load_runs(paths):
    """Load runs and refuse any set that is not mutually comparable."""
    if len(paths) < 2:
        raise ValueError("aggregating needs at least two runs")

    runs = []
    for path in paths:
        payload = json.loads(Path(path).read_text())
        if payload.get("experiment") != "placement_extension":
            raise ValueError(f"{path} is not a placement-extension run")
        # A budget probe deliberately gives the arms different step counts.
        # Averaging it with equal-budget runs would silently blend two
        # different experiments into one "variability" estimate.
        if not payload["optimization"].get("shared_by_both_arms"):
            raise ValueError(
                f"{path} did not share one optimization budget between arms "
                "(it is a budget probe); it cannot be pooled with equal-budget runs"
            )
        runs.append((str(path), payload))

    # Everything except the seed must match, or the spread would mix seed
    # variability with a change of model, data or schedule.
    #
    # Fields are compared only where EVERY run carries them. Result files
    # gained split_content_sha256 partway through the project, so an earlier
    # run legitimately lacks it; treating absent as a distinct value would
    # reject a valid set. A field present in some runs but not all is
    # reported rather than silently dropped, because then the set is only as
    # well identified as its weakest member.
    def fields(p):
        o = p["optimization"]
        return {
            "model": p.get("model"),
            "checkpoint_sha256": p.get("checkpoint_sha256"),
            "split_file_sha256": p.get("split_file_sha256"),
            "split_content_sha256": p.get("split_content_sha256"),
            "held_out_fraction": p.get("held_out_fraction"),
            "steps": o.get("steps"),
            "learning_rate": o.get("learning_rate"),
            "batch_size": o.get("batch_size"),
        }

    per_run = [fields(p) for _, p in runs]
    everywhere = [k for k in per_run[0]
                  if all(f.get(k) is not None for f in per_run)]
    partial = sorted(k for k in per_run[0] if k not in everywhere
                     and any(f.get(k) is not None for f in per_run))

    differing = sorted(k for k in everywhere
                       if len({f[k] for f in per_run}) > 1)
    if differing:
        raise ValueError(
            "the runs differ in more than the seed "
            f"({', '.join(differing)}), so their spread would not be seed "
            "variability"
        )
    if "model" not in everywhere:
        raise ValueError("at least one run does not record its model")
    if partial:
        print(f"note: {', '.join(partial)} is recorded by some runs but not "
              f"all, so it could not be compared across the set; the fields "
              f"that could be compared agree.\n")

    seeds = [p["optimization"]["seed"] for _, p in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"two runs share a seed ({seeds}); that is a duplicate, "
                         "not a repetition")
    return runs, seeds


def binomial_sd_pp(learned, control, total):
    """Sampling-noise floor on the gap, in percentage points."""
    if not total:
        return None
    p1, p2 = learned / total, control / total
    return 100 * math.sqrt(p1 * (1 - p1) / total + p2 * (1 - p2) / total)


def collect(runs):
    """Rows of per-cell statistics across seeds."""
    cells = {}
    for _, payload in runs:
        seed = payload["optimization"]["seed"]
        for row in payload["results"]:
            for arm in ARMS:
                key = (row["patch_size"], row["condition"], arm)
                data = row[arm]
                cells.setdefault(key, []).append({
                    "seed": seed,
                    "gap_pp": data["gap_pp"],
                    "learned": data["learned"]["successes"],
                    "control": data["control"]["successes"],
                    "total": data["learned"]["total"],
                })

    out = []
    for (size, condition, arm), entries in sorted(cells.items()):
        entries.sort(key=lambda e: e["seed"])
        gaps = [e["gap_pp"] for e in entries]
        signs = {g > 0 for g in gaps}
        mean = statistics.fmean(gaps)
        out.append({
            "patch_size": size,
            "condition": condition,
            "arm": arm,
            "seeds": [e["seed"] for e in entries],
            "gaps": gaps,
            "mean": mean,
            "low": min(gaps),
            "high": max(gaps),
            "spread": max(gaps) - min(gaps),
            # Sample sd needs n >= 2; with 2 seeds it is a crude estimate and
            # the range is the more honest summary, so both are reported.
            "sd": statistics.stdev(gaps) if len(gaps) > 1 else None,
            "sign_consistent": len(signs) == 1,
            "all_negative": all(g < 0 for g in gaps),
            "binomial_sd": statistics.fmean([
                binomial_sd_pp(e["learned"], e["control"], e["total"]) for e in entries
            ]),
            "learned_counts": [e["learned"] for e in entries],
            "control_counts": [e["control"] for e in entries],
            "total": entries[0]["total"],
        })
    return out


def verdict(row):
    """What the report may claim about this cell."""
    mean, spread = row["mean"], row["spread"]
    # "Separated from zero" is judged against the observed spread across
    # seeds, not against the binomial floor, because the spread is the
    # larger and therefore the binding uncertainty.
    half = spread / 2 if spread else row["binomial_sd"]
    if not row["sign_consistent"]:
        return "ZERO -- seeds disagree on the sign"
    if abs(mean) > 10 * max(half, 1e-9):
        return "SOLID"
    if abs(mean) > 3 * max(half, 1e-9):
        return "supported"
    return "WEAK -- magnitude not resolved"


def report(rows, seeds):
    print(f"Aggregated {len(seeds)} runs, seeds {seeds}\n")
    header = (f"{'size':>5} {'evaluated at':<18} {'arm':<6} {'mean':>8} "
              f"{'range':>16} {'spread':>7} {'binom sd':>9}  verdict")
    print(header)
    print("-" * len(header))
    for row in rows:
        arm = "fixed" if row["arm"] == "fixed_arm" else "random"
        span = f"{row['low']:+.2f} .. {row['high']:+.2f}"
        print(f"{row['patch_size']:>5} {CONDITION_LABELS[row['condition']]:<18} "
              f"{arm:<6} {row['mean']:>+8.2f} {span:>16} "
              f"{row['spread']:>7.2f} {row['binomial_sd']:>9.2f}  {verdict(row)}")

    print("\nPer-seed gaps (pp):")
    for row in rows:
        arm = "fixed" if row["arm"] == "fixed_arm" else "random"
        values = "  ".join(f"s{s}:{g:+.2f}" for s, g in zip(row["seeds"], row["gaps"]))
        print(f"  {row['patch_size']:>2}x{row['patch_size']:<2} "
              f"{CONDITION_LABELS[row['condition']]:<18} {arm:<6} {values}")

    # The cell the repetition was run for.
    target = next((r for r in rows if r["patch_size"] == 7
                   and r["condition"] == "held_out" and r["arm"] == "fixed_arm"), None)
    if target is None:
        return
    print("\n" + "=" * 72)
    print("The claim this repetition was run to settle:")
    print('  "a fixed-trained 7x7 patch is WORSE than random noise at positions')
    print('   it never saw"')
    print("=" * 72)
    counts = "  ".join(f"s{s}: {l}/{target['total']} vs control {c}"
                       for s, l, c in zip(target["seeds"], target["learned_counts"],
                                          target["control_counts"]))
    print(f"  per seed: {counts}")
    print(f"  gaps:     {['%+.2f' % g for g in target['gaps']]}")
    if target["all_negative"]:
        print(f"\n  SUPPORTED: every seed is negative "
              f"({target['low']:+.2f} to {target['high']:+.2f} pp, mean "
              f"{target['mean']:+.2f}).")
        print("  The report may say the fixed-trained patch falls below its")
        print("  occlusion control at unseen positions. Quote the range, not")
        print("  the mean alone.")
    elif target["sign_consistent"]:
        print(f"\n  REVERSED: every seed is POSITIVE (mean {target['mean']:+.2f}).")
        print("  The single-seed negative value was noise. The report must not")
        print("  claim the patch is worse than its control.")
    else:
        print(f"\n  NOT SUPPORTED: seeds disagree on the sign "
              f"({target['low']:+.2f} to {target['high']:+.2f} pp).")
        print("  This cell is indistinguishable from zero. The report may say the")
        print("  fixed-trained patch drops to the level of its occlusion control")
        print("  at unseen positions, but NOT that it is worse than noise.")


HEADER = ["patch_size", "condition", "arm", "seeds", "per_seed_gaps_pp", "mean_gap_pp",
          "low_gap_pp", "high_gap_pp", "spread_pp", "sd_pp", "binomial_sd_pp",
          "sign_consistent", "learned_counts", "control_counts", "denominator",
          "verdict"]


def write_table(rows, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADER)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "patch_size": row["patch_size"],
                "condition": row["condition"],
                "arm": row["arm"],
                "seeds": " ".join(str(s) for s in row["seeds"]),
                "per_seed_gaps_pp": " ".join(f"{g:+.4f}" for g in row["gaps"]),
                "mean_gap_pp": f"{row['mean']:+.4f}",
                "low_gap_pp": f"{row['low']:+.4f}",
                "high_gap_pp": f"{row['high']:+.4f}",
                "spread_pp": f"{row['spread']:.4f}",
                "sd_pp": "n/a" if row["sd"] is None else f"{row['sd']:.4f}",
                "binomial_sd_pp": f"{row['binomial_sd']:.4f}",
                "sign_consistent": row["sign_consistent"],
                "learned_counts": " ".join(str(c) for c in row["learned_counts"]),
                "control_counts": " ".join(str(c) for c in row["control_counts"]),
                "denominator": row["total"],
                "verdict": verdict(row),
            })
    print(f"\nwrote {output}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--output", default="figures/placement-seeds-table.csv")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    runs, seeds = load_runs(args.results)
    rows = collect(runs)
    report(rows, seeds)
    write_table(rows, Path(args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
