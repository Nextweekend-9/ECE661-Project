"""Re-evaluate saved placement-extension patches on a chosen split, no training.

The placement experiment (scripts/placement_experiment.py) trains its patches
and evaluates them on the validation split in one run, and saves every patch
under artifacts/placement/patches/<run>/. This script loads those saved
patches and evaluates them again, with the same placement policies, the same
positions and the same metric, on either split:

  --split val   is a REPRODUCTION CHECK. Every count must equal the committed
                result file exactly, or the script exits non-zero. Run it
                first: it proves the saved patches and this evaluation path
                are the ones that produced the published numbers.
  --split test  is the FINAL EVALUATION on the official test batch. It runs
                only after the checkpoint reproduces its recorded validation
                accuracy.

Nothing is optimized here, so no test image can influence any patch.

The held-out condition samples positions from a generator seeded with
seed + 1, rebuilt for every pass, exactly as the experiment does; on the
validation split that reproduces the original positions draw for draw, which
is what makes the exact-match check possible. The evaluation batch size
must therefore match the original run's (256, the experiment's default).

    python -m scripts.placement_final_eval \\
        --checkpoint checkpoints/densenet/best.pt \\
        --data-root data/cifar10-official \\
        --run artifacts/placement/densenet-placement-seed43.json \\
        --split test --output final_results/placement/densenet-placement-seed43.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from datasets.official_cifar10 import split_content_hash
from evaluation.placement import fixed_placement
from evaluation.records import save_predictions
from scripts.placement_experiment import (
    IMAGE_SIZE,
    evaluate,
    held_out_limit,
    held_out_placement,
    rate_payload,
    valid_range,
)
from scripts.transfer_eval import (
    load_evaluation_split,
    load_receiving_model,
    sha256,
    verify_load_path_on_val,
)

ARMS = ("fixed", "random")
CONDITIONS = ("matched_fixed", "held_out")
COUNT_FIELDS = ("successes", "total")


def load_run(path: Path) -> dict:
    run = json.loads(path.read_text())
    if run.get("experiment") != "placement_extension":
        raise ValueError(f"{path} is not a placement-extension result file")
    if not run["optimization"].get("shared_by_both_arms", True):
        raise ValueError(
            f"{path} is a budget probe (arms not equally budgeted); it is not "
            "the proposal's comparison and is not part of the final evaluation")
    return run


def load_patches(patch_dir: Path, run: dict, sizes) -> dict:
    """Load every saved patch and check it belongs to this run."""
    patches = {}
    for size in sizes:
        for arm in ARMS:
            for kind in ("learned", "control"):
                path = patch_dir / f"size-{size}-{arm}-{kind}.pt"
                payload = torch.load(path, map_location="cpu", weights_only=True)
                meta = payload["provenance"]
                expected = {"patch_size": size, "arm": f"{arm}_arm", "kind": kind,
                            "seed": run["optimization"]["seed"],
                            "checkpoint_sha256": run["checkpoint_sha256"]}
                for key, value in expected.items():
                    if meta.get(key) != value:
                        raise ValueError(
                            f"{path}: provenance {key}={meta.get(key)!r}, "
                            f"expected {value!r}; the patch is not from this run")
                patch = payload["patch"]
                if patch.shape != (3, size, size):
                    raise ValueError(f"{path}: shape {tuple(patch.shape)}")
                patches[(size, arm, kind)] = patch
    return patches


def compare_counts(fresh_rows, published_rows):
    """Every (successes, total) pair that differs from the published file."""
    published = {(row["patch_size"], row["condition"]): row for row in published_rows}
    mismatches = []
    for row in fresh_rows:
        old = published[(row["patch_size"], row["condition"])]
        for arm in ARMS:
            for kind in ("learned", "control"):
                new_counts = tuple(row[f"{arm}_arm"][kind][f] for f in COUNT_FIELDS)
                old_counts = tuple(old[f"{arm}_arm"][kind][f] for f in COUNT_FIELDS)
                if new_counts != old_counts:
                    mismatches.append((row["patch_size"], row["condition"], arm, kind,
                                       old_counts, new_counts))
    return mismatches


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data/cifar10-official")
    parser.add_argument("--model", default="densenet", choices=["densenet", "vgg", "resnet"])
    parser.add_argument("--run", required=True,
                        help="The committed placement result file whose patches to evaluate.")
    parser.add_argument("--patch-dir", default=None,
                        help="Defaults to artifacts/placement/patches/<run stem>.")
    parser.add_argument("--split", required=True, choices=["val", "test"])
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default=None, choices=["cpu", "cuda", "mps"])
    parser.add_argument("--output", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run_path = Path(args.run)
    run = load_run(run_path)
    seed = run["optimization"]["seed"]
    sizes = sorted({row["patch_size"] for row in run["results"]})
    patch_dir = Path(args.patch_dir or run_path.parent / "patches" / run_path.stem)

    checkpoint_hash = sha256(args.checkpoint)
    if checkpoint_hash != run["checkpoint_sha256"]:
        print(f"STOP: checkpoint {checkpoint_hash[:16]}... is not the one the run "
              f"used ({run['checkpoint_sha256'][:16]}...).")
        return 1
    if run["model"] != args.model:
        print(f"STOP: the run evaluated {run['model']}, not {args.model}.")
        return 1
    patches = load_patches(patch_dir, run, sizes)
    print(f"Run {run_path.name}: seed {seed}, sizes {sizes}, "
          f"{len(patches)} patches verified from {patch_dir}")

    model = load_receiving_model(args.model, args.checkpoint, device)
    gate = verify_load_path_on_val(model, args.data_root, args.checkpoint, device,
                                   args.eval_batch_size, args.num_workers)
    if gate is None:
        return 1

    dataset, test_provenance = load_evaluation_split(args.data_root, args.split)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.eval_batch_size, shuffle=False,
        num_workers=args.num_workers)
    print(f"\nSplit: {args.split} ({len(dataset)} images)")

    results, prediction_cases, records = [], {}, []
    clean = None
    for size in sizes:
        limit = valid_range(IMAGE_SIZE, size)
        withheld = held_out_limit(IMAGE_SIZE, size, run["held_out_fraction"])
        corner = IMAGE_SIZE - size

        def make_placement(condition, size=size, corner=corner, withheld=withheld):
            if condition == "matched_fixed":
                return lambda n: fixed_placement(n, IMAGE_SIZE, size,
                                                 top=corner, left=corner)
            return held_out_placement(
                size, withheld, torch.Generator().manual_seed(seed + 1))

        print(f"=== patch size {size} ===")
        for condition in CONDITIONS:
            row = {"patch_size": size, "condition": condition,
                   "held_out_limit": withheld, "valid_limit": limit}
            for arm in ARMS:
                learned_record, learned = evaluate(
                    model, loader, device, patches[(size, arm, "learned")],
                    make_placement(condition))
                control_record, control = evaluate(
                    model, loader, device, patches[(size, arm, "control")],
                    make_placement(condition))
                for record in (learned_record, control_record):
                    if records and not torch.equal(record.clean_predictions,
                                                   records[0].clean_predictions):
                        raise RuntimeError("clean predictions differ between passes; "
                                           "the model is not frozen")
                    records.append(record)
                prediction_cases[f"size-{size}-{condition}-{arm}-learned"] = \
                    learned_record.patched_predictions
                prediction_cases[f"size-{size}-{condition}-{arm}-control"] = \
                    control_record.patched_predictions
                row[f"{arm}_arm"] = {
                    "learned": rate_payload(learned),
                    "control": rate_payload(control),
                    "gap_pp": (None if learned.rate is None or control.rate is None
                               else (learned.rate - control.rate) * 100),
                }
                gap = row[f"{arm}_arm"]["gap_pp"]
                print(f"  {condition:>14} | {arm:>6} arm | learned {learned} | "
                      f"control {control} | gap "
                      f"{'n/a' if gap is None else f'{gap:+.2f}pp'}")
            if clean is None:
                from evaluation.metrics import clean_accuracy
                clean = clean_accuracy(records[0])
                print(f"  clean accuracy on this split: {clean}")
            row["clean_accuracy"] = rate_payload(clean)
            results.append(row)

    reproduction = None
    if args.split == "val":
        mismatches = compare_counts(results, run["results"])
        reproduction = {"compared_against": str(run_path),
                        "counts_compared": 2 * len(ARMS) * len(results),
                        "mismatches": len(mismatches)}
        if mismatches:
            print(f"\nREPRODUCTION FAILED: {len(mismatches)} counts differ from "
                  f"{run_path.name}:")
            for item in mismatches:
                print(f"  size {item[0]} {item[1]} {item[2]} {item[3]}: "
                      f"published {item[4]}, now {item[5]}")
        else:
            print(f"\nREPRODUCED: all {reproduction['counts_compared']} counts equal "
                  f"{run_path.name} exactly.")

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        provenance = {
            "experiment": "placement_extension_reevaluation",
            "model": args.model,
            "checkpoint_sha256": checkpoint_hash,
            "split": args.split,
            "patch_seed": seed,
            "source_run": str(run_path),
        }
        output.write_text(json.dumps({
            **provenance,
            "checkpoint": str(args.checkpoint),
            "patch_dir": str(patch_dir),
            "split_images": len(dataset),
            "split_content_sha256": split_content_hash(args.data_root),
            "optimization": run["optimization"],
            "held_out_fraction": run["held_out_fraction"],
            "eval_batch_size": args.eval_batch_size,
            "official_test_evaluated": args.split == "test",
            "test_provenance": test_provenance,
            "validation_load_path_gate": rate_payload(gate),
            "validation_reproduction": reproduction,
            "results": results,
        }, indent=2))
        written = save_predictions(
            output.parent / "predictions" / f"{output.stem}.npz",
            labels=records[0].labels, clean_predictions=records[0].clean_predictions,
            cases=prediction_cases, provenance=provenance)
        print(f"\nWrote {output}\nWrote {len(prediction_cases)} prediction vectors to {written}")

    if reproduction is not None and reproduction["mismatches"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
