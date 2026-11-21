"""Tabulate the transfer and placement final evaluation, and gate it.

Reads the JSON files written by scripts/run_transfer_placement_final.py and
writes, in each of final_results/transfer/untargeted, .../targeted and
final_results/placement:

  results.csv                one row per (run, configuration), both splits
  validation_comparison.csv  the same configuration on val and test side by side
  summary.json               per-configuration mean / min / max over seeds
                             on the test split, plus the reproduction check

The reproduction check is the gate the team agreed on: before any test
number is used, the seed-42 VALIDATION counts produced by this evaluation
path must equal the committed validation result files exactly (and the
placement re-evaluation checks itself the same way). The check is recorded
in every summary.json, and the script exits non-zero if it fails.

    python -m scripts.summarize_final_results --out final_results
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

COMMITTED_TRANSFER = {
    ("untargeted", "densenet"): "artifacts/transfer/densenet-from-resnet.json",
    ("untargeted", "vgg"): "artifacts/transfer/vgg-from-resnet.json",
    ("targeted", "densenet"): "artifacts/transfer/densenet-targeted-from-resnet.json",
    ("targeted", "vgg"): "artifacts/transfer/vgg-targeted-from-resnet.json",
}
SEEDS = (42, 43, 44)


def natural(key):
    """Sort mixed tuples numerically where possible (3 before 16)."""
    items = key if isinstance(key, tuple) else (key,)
    return tuple((0, item, "") if isinstance(item, int) else
                 natural(item) if isinstance(item, tuple) else (1, 0, str(item))
                 for item in items)


def rate(counts):
    return None if not counts["total"] else counts["successes"] / counts["total"]


def transfer_rows(path: Path, attack: str):
    run = json.loads(path.read_text())
    for result in run["results"]:
        learned, control = result["learned_patch_asr"], result["random_patch_asr"]
        lr, cr = rate(learned), rate(control)
        yield {
            "attack": attack,
            "receiving_model": run["receiving_model"],
            "patch_seed": run["patch_seed"],
            "split": run["split"],
            "patch_size": result["patch_size"],
            "target_class": result.get("target_class", ""),
            "clean_correct": result["clean_accuracy"]["successes"],
            "split_images": result["clean_accuracy"]["total"],
            "learned_successes": learned["successes"],
            "control_successes": control["successes"],
            "eligible": learned["total"],
            "learned_asr": lr,
            "control_asr": cr,
            "gap_pp": None if lr is None or cr is None else (lr - cr) * 100,
            "ratio_to_control": None if not cr or lr is None else lr / cr,
        }


def placement_rows(path: Path):
    run = json.loads(path.read_text())
    for result in run["results"]:
        for arm in ("fixed", "random"):
            block = result[f"{arm}_arm"]
            lr, cr = rate(block["learned"]), rate(block["control"])
            yield {
                "patch_seed": run["patch_seed"],
                "split": run["split"],
                "patch_size": result["patch_size"],
                "condition": result["condition"],
                "arm": arm,
                "clean_correct": result["clean_accuracy"]["successes"],
                "split_images": result["clean_accuracy"]["total"],
                "learned_successes": block["learned"]["successes"],
                "control_successes": block["control"]["successes"],
                "eligible": block["learned"]["total"],
                "learned_asr": lr,
                "control_asr": cr,
                "gap_pp": None if lr is None or cr is None else (lr - cr) * 100,
            }


def config_key(row, kind):
    if kind == "placement":
        return (row["patch_size"], row["condition"], row["arm"])
    return (row["receiving_model"], row["patch_size"], row["target_class"])


def reproduce_transfer(rows, attack):
    """Compare seed-42 validation counts with the committed result files."""
    checks = []
    for (kind, model), committed_path in COMMITTED_TRANSFER.items():
        if kind != attack:
            continue
        committed = json.loads(Path(committed_path).read_text())
        published = {(r["patch_size"], r.get("target_class", "")): r for r in committed["results"]}
        fresh = [r for r in rows if r["receiving_model"] == model
                 and r["patch_seed"] == 42 and r["split"] == "val"]
        mismatches = []
        for row in fresh:
            old = published[(row["patch_size"], row["target_class"])]
            pairs = {
                "learned": ((old["learned_patch_asr"]["successes"], old["learned_patch_asr"]["total"]),
                            (row["learned_successes"], row["eligible"])),
                "control": ((old["random_patch_asr"]["successes"], old["random_patch_asr"]["total"]),
                            (row["control_successes"], row["eligible"])),
            }
            mismatches += [(row["patch_size"], row["target_class"], name, a, b)
                           for name, (a, b) in pairs.items() if a != b]
        checks.append({"receiving_model": model, "compared_against": committed_path,
                       "configurations": len(fresh), "expected": len(published),
                       "mismatches": [list(m) for m in mismatches],
                       "passed": len(fresh) == len(published) and not mismatches})
    return checks


def aggregate(rows, kind):
    """Mean / min / max over the three seeds, test split only."""
    groups = {}
    for row in rows:
        if row["split"] == "test":
            groups.setdefault(config_key(row, kind), []).append(row)
    summary = []
    for key, members in sorted(groups.items(), key=lambda item: natural(item[0])):
        entry = dict(zip(("patch_size", "condition", "arm") if kind == "placement"
                         else ("receiving_model", "patch_size", "target_class"), key))
        entry["seeds"] = sorted(m["patch_seed"] for m in members)
        for field in ("learned_asr", "control_asr", "gap_pp"):
            values = [m[field] for m in members if m[field] is not None]
            entry[field] = (None if not values else {
                "mean": statistics.mean(values), "min": min(values), "max": max(values),
                "per_seed": {m["patch_seed"]: m[field] for m in members}})
        signs = {g > 0 for g in (m["gap_pp"] for m in members) if g is not None and g != 0}
        entry["gap_sign_agrees_across_seeds"] = len(signs) <= 1
        summary.append(entry)
    return summary


def compare_splits(rows, kind):
    by_key = {}
    for row in rows:
        by_key.setdefault((row["patch_seed"], config_key(row, kind)), {})[row["split"]] = row
    out = []
    for (seed, key), splits in sorted(by_key.items(), key=lambda item: natural(item[0])):
        if {"val", "test"} - splits.keys():
            continue
        val, test = splits["val"], splits["test"]
        record = {"patch_seed": seed}
        record.update(dict(zip(("patch_size", "condition", "arm") if kind == "placement"
                               else ("receiving_model", "patch_size", "target_class"), key)))
        for field in ("learned_asr", "control_asr", "gap_pp"):
            record[f"val_{field}"] = val[field]
            record[f"test_{field}"] = test[field]
        record["test_minus_val_gap_pp"] = (None if val["gap_pp"] is None or test["gap_pp"] is None
                                           else test["gap_pp"] - val["gap_pp"])
        out.append(record)
    return out


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in row.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="final_results")
    args = parser.parse_args(argv)
    out = Path(args.out)
    ok = True

    for attack in ("untargeted", "targeted"):
        folder = out / "transfer" / attack
        rows = [row for path in sorted(folder.glob("*-seed*-*.json"))
                for row in transfer_rows(path, attack)]
        if not rows:
            print(f"{folder}: no result files")
            ok = False
            continue
        checks = reproduce_transfer(rows, attack)
        passed = all(check["passed"] for check in checks)
        ok &= passed
        write_csv(folder / "results.csv", rows)
        write_csv(folder / "validation_comparison.csv", compare_splits(rows, attack))
        (folder / "summary.json").write_text(json.dumps({
            "attack": attack, "source_model": "ResNet-18 (seeds 42, 43, 44)",
            "evaluated_splits": sorted({r["split"] for r in rows}),
            "runs": sorted({(r["receiving_model"], r["patch_seed"], r["split"]) for r in rows}),
            "validation_reproduction_of_committed_seed42": checks,
            "reproduction_passed": passed,
            "test_split_across_seeds": aggregate(rows, attack),
        }, indent=2, default=list))
        print(f"{folder}: {len(rows)} rows; seed-42 validation reproduction "
              f"{'PASSED' if passed else 'FAILED'}")
        for check in checks:
            print(f"  {check['receiving_model']}: {check['configurations']}/{check['expected']} "
                  f"configurations, {len(check['mismatches'])} mismatching counts")

    folder = out / "placement"
    runs = [json.loads(p.read_text()) for p in sorted(folder.glob("*-seed*-*.json"))]
    rows = [row for path in sorted(folder.glob("*-seed*-*.json")) for row in placement_rows(path)]
    if rows:
        reproductions = [{"patch_seed": r["patch_seed"], **r["validation_reproduction"]}
                         for r in runs if r["split"] == "val"]
        passed = (len(reproductions) == len(SEEDS)
                  and all(r["mismatches"] == 0 for r in reproductions))
        ok &= passed
        write_csv(folder / "results.csv", rows)
        write_csv(folder / "validation_comparison.csv", compare_splits(rows, "placement"))
        (folder / "summary.json").write_text(json.dumps({
            "experiment": "placement_extension", "model": "densenet",
            "evaluated_splits": sorted({r["split"] for r in rows}),
            "validation_reproduction_of_committed_runs": reproductions,
            "reproduction_passed": passed,
            "test_split_across_seeds": aggregate(rows, "placement"),
        }, indent=2, default=list))
        print(f"{folder}: {len(rows)} rows; validation reproduction "
              f"{'PASSED' if passed else 'FAILED'} ({len(reproductions)} of {len(SEEDS)} seeds)")
    else:
        print(f"{folder}: no result files")
        ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
