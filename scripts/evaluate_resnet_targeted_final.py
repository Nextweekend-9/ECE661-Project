"""Recheck all ResNet targeted patches on validation, then evaluate on test."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from datasets.official_cifar10 import sha256, split_content_hash
from evaluation.evaluator import collect_predictions
from evaluation.metrics import clean_accuracy, targeted_asr
from evaluation.placement import fixed_placement
from evaluation.records import save_predictions
from models.resnet import CIFARResNet18
from scripts.evaluate_resnet_untargeted_final import load_evaluation_dataset
from scripts.run_untargeted_patch import load_victim_checkpoint
from scripts.targeted_transfer_eval import load_targeted_artifacts


SEEDS = (42, 43, 44)
SIZES = (3, 5, 7, 16)
TARGETS = tuple(range(10))
EXPECTED_CASES = {(seed, size, target) for seed in SEEDS
                  for size in SIZES for target in TARGETS}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--artifact-root", default="artifacts")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--validation-report", help="Required for test only")
    parser.add_argument("--device", required=True, choices=("cpu", "cuda", "mps"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or args.num_workers < 0:
        parser.error("batch-size must be positive and num-workers non-negative")
    if (args.split == "test") != (args.validation_report is not None):
        parser.error("validation-report is required only for test")
    if Path(args.output_dir).exists():
        parser.error("output-dir already exists; existing results are never overwritten")
    return args


def load_patch_sets(root, checkpoint_hash, provenance):
    """Verify each committed patch and the complete three-seed experiment matrix."""
    result = {}
    identities = {}
    found = set()
    for seed in SEEDS:
        directory = Path(root) / ("resnet-targeted" if seed == 42 else
                                  f"resnet-targeted-seed{seed}")
        manifest, entries = load_targeted_artifacts(directory)
        data = manifest["data"]
        optimization = manifest["optimization"]
        if (manifest["source_checkpoint_sha256"] != checkpoint_hash or
                data["provenance"]["archive_sha256"] != provenance["archive_sha256"] or
                data["provenance"]["split_file_sha256"] != provenance["split_file_sha256"] or
                data["train_count"] != 45000 or data["validation_count"] != 5000 or
                optimization != {"optimizer": "Adam", "learning_rate": 0.05,
                                 "steps": 500, "batch_size": 128, "seed": seed} or
                len(entries) != len(SIZES) * len(TARGETS)):
            raise ValueError(f"Seed {seed} manifest is incompatible with the victim or data")
        for entry, payload in entries:
            size = int(entry["patch_size"])
            target = int(entry["target_class"])
            identity = (seed, size, target)
            location = (32 - size, 32 - size)
            if (identity in found or size not in SIZES or target not in TARGETS or
                    tuple(entry["location"]) != location or
                    tuple(payload["location"]) != location or
                    payload.get("checkpoint_sha256") != checkpoint_hash):
                raise ValueError(f"Seed {seed} size {size} target {target} metadata mismatch")
            found.add(identity)
            for key in ("learned_patch", "random_patch"):
                pixels = payload[key]
                if (not isinstance(pixels, torch.Tensor) or
                        pixels.shape != (3, size, size) or pixels.dtype != torch.float32 or
                        not torch.isfinite(pixels).all().item() or
                        pixels.min().item() < 0 or pixels.max().item() > 1):
                    raise ValueError(f"Seed {seed} size {size} target {target} invalid {key}")
        result[seed] = entries
        identities[str(seed)] = sha256(directory / "manifest.json")
    if found != EXPECTED_CASES:
        raise ValueError("Targeted artifacts do not cover the complete 120-case matrix")
    return result, identities


def validation_reference(patch_sets):
    """Use each verified manifest's original full-validation counts."""
    return {(seed, int(entry["patch_size"]), int(entry["target_class"])):
            (entry["eligible_count"], entry["learned_successes"],
             entry["random_successes"])
            for seed, entries in patch_sets.items() for entry, _ in entries}


def verify_validation_gate(path, checkpoint_hash, identities, archive_hash):
    """Require an exact full-validation recheck of these same patches."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = report.get("results", [])
    cases = {(row.get("seed"), row.get("patch_size"), row.get("target_class"))
             for row in rows if isinstance(row, dict)}
    if (report.get("scope") != "FULL_VALIDATION_RECHECK" or
            report.get("validation_verified") is not True or
            report.get("official_test_evaluated") is not False or
            report.get("split_images") != 5000 or
            report.get("checkpoint_sha256") != checkpoint_hash or
            report.get("artifact_manifest_sha256") != identities or
            report.get("dataset_archive_sha256") != archive_hash or
            len(rows) != 120 or cases != EXPECTED_CASES):
        raise ValueError("The validation report does not authorize this test run")


def evaluate_patch_sets(model, loader, patch_sets, device, reference=None):
    """Collect predictions with Han's interface and use shared targeted ASR."""
    rows = []
    prediction_sets = {}
    clean_reference = None
    started = perf_counter()
    for seed in SEEDS:
        cases = {}
        for entry, payload in patch_sets[seed]:
            size = int(entry["patch_size"])
            target = int(entry["target_class"])
            top, left = (int(value) for value in payload["location"])

            def placement(count, top=top, left=left, size=size):
                return fixed_placement(count, 32, size, top=top, left=left)

            learned = collect_predictions(model, loader, device=device,
                                          patch=payload["learned_patch"], placement=placement)
            control = collect_predictions(model, loader, device=device,
                                          patch=payload["random_patch"], placement=placement)
            if (not torch.equal(learned.labels, control.labels) or
                    not torch.equal(learned.clean_predictions, control.clean_predictions)):
                raise RuntimeError("Learned and random controls have different clean predictions")
            clean = clean_accuracy(learned)
            learned_asr = targeted_asr(learned, target)
            random_asr = targeted_asr(control, target)
            counts = (learned_asr.total, learned_asr.successes, random_asr.successes)
            if (learned_asr.total != random_asr.total or
                    (reference is not None and counts != reference[(seed, size, target)])):
                raise ValueError(f"Seed {seed} size {size} target {target} validation counts differ")
            if clean_reference is None:
                clean_reference = learned
            elif (not torch.equal(clean_reference.labels, learned.labels) or
                  not torch.equal(clean_reference.clean_predictions, learned.clean_predictions)):
                raise RuntimeError("Clean predictions differ across patches or seeds")
            cases[f"target-{target}-size-{size}-learned"] = learned.patched_predictions
            cases[f"target-{target}-size-{size}-control"] = control.patched_predictions
            rows.append({
                "seed": seed, "patch_size": size, "target_class": target,
                "location": [top, left], "patch_sha256": entry["sha256"],
                "total_samples": clean.total, "clean_correct": clean.successes,
                "clean_accuracy": clean.rate, "asr_denominator": learned_asr.total,
                "learned_successes": learned_asr.successes,
                "random_successes": random_asr.successes,
                "learned_asr": learned_asr.rate, "random_asr": random_asr.rate,
            })
            if len(rows) % 5 == 0 or len(rows) == 120:
                elapsed = perf_counter() - started
                eta = elapsed / len(rows) * (120 - len(rows))
                print(f"{len(rows)}/120 cases: seed={seed} size={size} target={target}; "
                      f"elapsed={elapsed:.1f}s ETA={eta:.1f}s", flush=True)
        prediction_sets[seed] = cases
    return rows, clean_reference, prediction_sets


def main(argv=None):
    args = parse_args(argv)
    root = Path(args.data_root)
    dataset, provenance = load_evaluation_dataset(root, args.split)
    model = CIFARResNet18()
    checkpoint = load_victim_checkpoint(args.checkpoint, model, provenance)
    patch_sets, identities = load_patch_sets(args.artifact_root, checkpoint["sha256"], provenance)
    if args.split == "test":
        verify_validation_gate(args.validation_report, checkpoint["sha256"], identities,
                               provenance["archive_sha256"])
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    model.to(device)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)
    reference = validation_reference(patch_sets) if args.split == "val" else None
    rows, clean, predictions = evaluate_patch_sets(model, loader, patch_sets, device, reference)
    expected_count = 5000 if args.split == "val" else 10000
    if len(clean) != expected_count or len(rows) != 120:
        raise RuntimeError("Evaluation did not cover the complete intended split and matrix")
    report = {
        "scope": "FULL_VALIDATION_RECHECK" if args.split == "val" else "FINAL_TEST",
        "validation_verified": True,
        "official_test_evaluated": args.split == "test",
        "checkpoint_sha256": checkpoint["sha256"],
        "artifact_manifest_sha256": identities,
        "validation_report_sha256": (sha256(args.validation_report)
                                     if args.split == "test" else None),
        "dataset_archive_sha256": provenance["archive_sha256"],
        "split_content_sha256": split_content_hash(root) if args.split == "val" else None,
        "test_batch_sha256": (sha256(root / CIFAR10.base_folder / CIFAR10.test_list[0][0])
                              if args.split == "test" else None),
        "split_images": expected_count,
        "metric_interface": "evaluation.metrics.clean_accuracy/targeted_asr",
        "asr_denominator": "clean-correct images with true label different from target_class",
        "results": rows,
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for seed in SEEDS:
        save_predictions(output / f"predictions-seed{seed}.npz", labels=clean.labels,
                         clean_predictions=clean.clean_predictions,
                         cases=predictions[seed],
                         provenance={"scope": report["scope"], "seed": seed,
                                     "checkpoint_sha256": checkpoint["sha256"]})
    print(f"Saved {report['scope']} results to {output}", flush=True)


if __name__ == "__main__":
    main()
