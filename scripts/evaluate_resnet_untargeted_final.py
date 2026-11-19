"""Recheck ResNet untargeted patches on validation, then evaluate on test.

This entry point evaluates existing patches only. It never trains a model or
patch, and its test mode requires a successful full-validation recheck report.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
from torchvision.datasets.utils import check_integrity
from torchvision.transforms import ToTensor

from datasets.official_cifar10 import CLASS_NAMES, OfficialCIFAR10, sha256, split_content_hash
from evaluation.evaluator import collect_predictions
from evaluation.metrics import clean_accuracy, untargeted_asr
from evaluation.placement import fixed_placement
from evaluation.records import save_predictions
from models.resnet import CIFARResNet18
from scripts.run_untargeted_patch import load_victim_checkpoint
from scripts.transfer_eval import load_artifacts


SEEDS = (42, 43, 44)
SIZES = (3, 5, 7, 16)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--artifact-root", default="artifacts")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--validation-report", help="Required for test; created by this CLI on val")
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


def load_evaluation_dataset(root, split):
    """Keep the official test partition separate from the train/val adapter."""
    root = Path(root)
    validation = OfficialCIFAR10(root, "val")
    if len(validation) != 5000 or tuple(validation.classes) != CLASS_NAMES:
        raise ValueError("Official validation split or class order changed")
    if split == "val":
        return validation, validation.provenance
    if split != "test":
        raise ValueError("split must be val or test")
    test_file = root / CIFAR10.base_folder / CIFAR10.test_list[0][0]
    if not check_integrity(str(test_file), CIFAR10.test_list[0][1]):
        raise ValueError("Official CIFAR-10 test batch is missing or corrupted")
    test = CIFAR10(root=str(root), train=False, download=False, transform=ToTensor())
    if len(test) != 10000 or tuple(test.classes) != CLASS_NAMES:
        raise ValueError("Official test split or class order changed")
    return test, validation.provenance


def load_patch_sets(root, checkpoint_hash, provenance):
    """Use Han's hash-checking artifact loader for all three source seeds."""
    result = {}
    identities = {}
    for seed in SEEDS:
        directory = Path(root) / ("resnet-untargeted" if seed == 42 else
                                  f"resnet-untargeted-seed{seed}")
        manifest, entries = load_artifacts(directory)
        source_hash = (manifest["victim"]["best_checkpoint_sha256"] if seed == 42 else
                       manifest["source_checkpoint_sha256"])
        source_data = (manifest["dataset_provenance"] if seed == 42 else
                       manifest["data"]["provenance"])
        if (source_hash != checkpoint_hash or
                source_data["archive_sha256"] != provenance["archive_sha256"] or
                source_data["split_file_sha256"] != provenance["split_file_sha256"] or
                manifest["optimization"]["seed"] != seed or
                [int(entry["size"]) for entry, _ in entries] != list(SIZES)):
            raise ValueError(f"Seed {seed} manifest is incompatible with the victim or data")
        for entry, payload in entries:
            size = int(entry["size"])
            expected_location = (32 - size, 32 - size)
            if (tuple(entry["location"]) != expected_location or
                    tuple(payload["location"]) != expected_location or
                    payload.get("checkpoint_sha256") != checkpoint_hash):
                raise ValueError(f"Seed {seed} size {size} placement or checkpoint mismatch")
            for key in ("learned_patch", "random_patch"):
                pixels = payload[key]
                if (pixels.shape != (3, size, size) or pixels.dtype != torch.float32 or
                        not torch.isfinite(pixels).all().item() or
                        pixels.min().item() < 0 or pixels.max().item() > 1):
                    raise ValueError(f"Seed {seed} size {size} has invalid {key}")
        result[seed] = entries
        identities[str(seed)] = sha256(directory / "manifest.json")
    return result, identities


def validation_reference(root, checkpoint_hash):
    """Read published seed-42 counts and seed-repeat manifest counts."""
    original = json.loads((Path(root) / "transfer" / "resnet-white-box.json").read_text())
    if (original.get("checkpoint_sha256") != checkpoint_hash or
            original.get("split") != "val" or original.get("split_images") != 5000 or
            original.get("official_test_evaluated") is not False):
        raise ValueError("Published ResNet validation reference is incompatible")
    reference = {}
    for row in original["results"]:
        size = int(row["patch_size"])
        reference[(42, size)] = (
            row["clean_accuracy"]["successes"],
            row["learned_patch_asr"]["successes"],
            row["random_patch_asr"]["successes"],
        )
    for seed in (43, 44):
        manifest = json.loads((Path(root) / f"resnet-untargeted-seed{seed}" /
                               "manifest.json").read_text())
        for row in manifest["patches"]:
            reference[(seed, int(row["size"]))] = (
                row["eligible_count"], row["learned_successes"],
                row["random_successes"],
            )
    if set(reference) != {(seed, size) for seed in SEEDS for size in SIZES}:
        raise ValueError("Validation reference does not cover exactly twelve configurations")
    return reference


def verify_validation_gate(path, checkpoint_hash, identities, archive_hash):
    """Reject test evaluation unless the exact patches passed validation."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if (report.get("scope") != "FULL_VALIDATION_RECHECK" or
            report.get("validation_verified") is not True or
            report.get("official_test_evaluated") is not False or
            report.get("checkpoint_sha256") != checkpoint_hash or
            report.get("artifact_manifest_sha256") != identities or
            report.get("dataset_archive_sha256") != archive_hash or
            len(report.get("results", [])) != 12):
        raise ValueError("The validation report does not authorize this test run")


def evaluate_patch_sets(model, loader, patch_sets, device, reference=None):
    """Collect aligned predictions and score them with Han's shared metrics."""
    rows = []
    prediction_sets = {}
    clean_reference = None
    for seed in SEEDS:
        cases = {}
        for entry, payload in patch_sets[seed]:
            size = int(entry["size"])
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
            learned_asr = untargeted_asr(learned)
            random_asr = untargeted_asr(control)
            counts = (clean.successes, learned_asr.successes, random_asr.successes)
            if (reference is not None and counts != reference[(seed, size)]) or (
                    learned_asr.total != clean.successes or random_asr.total != clean.successes):
                raise ValueError(f"Seed {seed} size {size} validation counts differ from the reference")
            if clean_reference is None:
                clean_reference = learned
            elif (not torch.equal(clean_reference.labels, learned.labels) or
                  not torch.equal(clean_reference.clean_predictions, learned.clean_predictions)):
                raise RuntimeError("Clean predictions differ across patches or seeds")
            cases[f"size-{size}-learned"] = learned.patched_predictions
            cases[f"size-{size}-control"] = control.patched_predictions
            rows.append({
                "seed": seed, "patch_size": size, "location": [top, left],
                "patch_sha256": entry["sha256"],
                "total_samples": clean.total, "clean_correct": clean.successes,
                "clean_accuracy": clean.rate,
                "learned_successes": learned_asr.successes,
                "random_successes": random_asr.successes,
                "asr_denominator": learned_asr.total,
                "learned_asr": learned_asr.rate, "random_asr": random_asr.rate,
            })
            print(f"seed={seed} size={size}: clean {clean}; learned {learned_asr}; "
                  f"random {random_asr}", flush=True)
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
    reference = (validation_reference(args.artifact_root, checkpoint["sha256"])
                 if args.split == "val" else None)
    rows, clean, predictions = evaluate_patch_sets(model, loader, patch_sets, device, reference)
    expected_count = 5000 if args.split == "val" else 10000
    if len(clean) != expected_count or len(rows) != 12:
        raise RuntimeError("Evaluation did not cover the complete intended split and matrix")
    report = {
        "scope": "FULL_VALIDATION_RECHECK" if args.split == "val" else "FINAL_TEST",
        "validation_verified": args.split == "val",
        "official_test_evaluated": args.split == "test",
        "checkpoint_sha256": checkpoint["sha256"],
        "artifact_manifest_sha256": identities,
        "dataset_archive_sha256": provenance["archive_sha256"],
        "split_content_sha256": split_content_hash(root) if args.split == "val" else None,
        "test_batch_sha256": (sha256(root / CIFAR10.base_folder / CIFAR10.test_list[0][0])
                              if args.split == "test" else None),
        "split_images": expected_count,
        "metric_interface": "evaluation.metrics.clean_accuracy/untargeted_asr",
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
