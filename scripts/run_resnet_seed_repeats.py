"""Plan, run, verify and export selected ResNet patch seed repeats.

The default action is read-only. --execute trains missing groups sequentially.
Seed 42 artifacts and results are never selected or written by this script.
"""

import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from scripts.run_resnet_targeted_matrix import sha256, validate_existing as validate_targeted


EXPECTED_CHECKPOINT = "c5eca7fc0abeb52861e5a15ccc1fba1a09ea359f4854bb599e05b79885030125"
SIZES = (3, 5, 7, 16)
FILES = ("patch.pt", "optimization.csv", "evaluation.json", "config.json")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--execute", action="store_true", help="Train and export; otherwise print the plan")
    parser.add_argument("--seeds", type=int, nargs="+", default=[43, 44])
    parser.add_argument("--untargeted-sizes", type=int, nargs="+", choices=SIZES, default=[7, 16])
    parser.add_argument("--targeted-sizes", type=int, nargs="+", choices=SIZES, default=[16])
    parser.add_argument("--targets", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--data-root", default="data/cifar10-official")
    parser.add_argument("--checkpoint", default="results/resnet/full-20261106-seed42-100ep/full/best.pt")
    parser.add_argument("--results-root", default="results/resnet/seed-repeats")
    parser.add_argument("--artifacts-root", default="artifacts")
    args = parser.parse_args(argv)
    if (len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed == 42 for seed in args.seeds)
            or len(set(args.targets)) != len(args.targets) or any(not 0 <= target <= 9 for target in args.targets)
            or len(set(args.untargeted_sizes)) != len(args.untargeted_sizes)
            or len(set(args.targeted_sizes)) != len(args.targeted_sizes)):
        parser.error("Seeds must be distinct and exclude 42; sizes and target classes must be valid and distinct")
    return args


def configurations(args):
    for seed in args.seeds:
        for size in args.untargeted_sizes:
            yield seed, "untargeted", size, None
        for size in args.targeted_sizes:
            for target in args.targets:
                yield seed, "targeted", size, target


def paths(args, seed, attack, size, target):
    root = Path(args.results_root).resolve() / f"{attack}-seed{seed}"
    name = f"size-{size}" if target is None else f"target-{target}-size-{size}"
    return root, root / "full" / name, root / "_logs" / f"{name}.log"


def validate_untargeted(folder, size, seed, checkpoint_hash, data_root, checkpoint):
    if any(not (folder / name).is_file() for name in FILES):
        raise ValueError(f"Incomplete untargeted result: {folder}")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    expected = {"mode": "full", "device": "cuda", "patch_size": size, "seed": seed,
                "steps": 500, "batch_size": 128, "learning_rate": 0.05, "eval_batches": None}
    if any(config["configuration"].get(key) != value for key, value in expected.items()):
        raise ValueError(f"Untargeted configuration mismatch: {folder}")
    for key, expected_path in (("data_root", data_root), ("checkpoint", checkpoint)):
        if Path(config["configuration"][key]).resolve() != Path(expected_path).resolve():
            raise ValueError(f"Untargeted {key} mismatch: {folder}")
    if (config.get("scope") != "FULL_VALIDATION"
            or config.get("checkpoint", {}).get("sha256") != checkpoint_hash
            or tuple(config.get("location", [])) != (32 - size, 32 - size)):
        raise ValueError(f"Untargeted checkpoint, scope or location mismatch: {folder}")
    evaluation = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
    denominator = evaluation.get("clean_correct")
    if (evaluation.get("scope") != "FULL_VALIDATION" or evaluation.get("total_samples") != 5000
            or type(denominator) is not int or not 0 < denominator <= 5000):
        raise ValueError(f"Untargeted evaluation incomplete: {folder}")
    for prefix in ("learned", "random"):
        successes = evaluation.get(f"{prefix}_successes")
        rate = evaluation.get(f"{prefix}_asr")
        if (type(successes) is not int or not 0 <= successes <= denominator
                or rate is None or not math.isfinite(rate)
                or abs(rate - successes / denominator) > 1e-8):
            raise ValueError(f"Untargeted ASR mismatch: {folder}")
    with (folder / "optimization.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if [int(row["step"]) for row in rows] != list(range(1, 501)):
        raise ValueError(f"Untargeted optimization history incomplete: {folder}")
    if any(not all(math.isfinite(float(row[key])) for key in ("loss", "patch_grad_norm")) for row in rows):
        raise ValueError(f"Untargeted optimization metrics non-finite: {folder}")
    payload = torch.load(folder / "patch.pt", map_location="cpu", weights_only=True)
    if (payload.get("checkpoint_sha256") != checkpoint_hash or payload.get("patch_size") != size
            or tuple(payload.get("location", ())) != (32 - size, 32 - size)):
        raise ValueError(f"Untargeted patch metadata mismatch: {folder}")
    for key in ("learned_patch", "random_patch"):
        patch = payload.get(key)
        if (not isinstance(patch, torch.Tensor) or patch.shape != (3, size, size)
                or patch.dtype != torch.float32 or not torch.isfinite(patch).all().item()
                or patch.min().item() < 0 or patch.max().item() > 1):
            raise ValueError(f"Untargeted {key} invalid: {folder}")
    return evaluation, config["dataset_provenance"]


def validate_group(args, seed, attack, size, target, checkpoint_hash):
    _, folder, _ = paths(args, seed, attack, size, target)
    data = str(Path(args.data_root).resolve())
    checkpoint = str(Path(args.checkpoint).resolve())
    if attack == "targeted":
        evaluation = validate_targeted(folder, size, target, checkpoint_hash, data, checkpoint, seed=seed)
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if (manifest["optimization"].get("seed") != seed
                or config.get("non_target_training_samples") != 40500):
            raise ValueError(f"Targeted seed or training subset mismatch: {folder}")
        provenance = config["dataset_provenance"]
    else:
        evaluation, provenance = validate_untargeted(folder, size, seed, checkpoint_hash, data, checkpoint)
    return evaluation, provenance


def export_seed(args, seed, attack, groups, checkpoint_hash):
    """Copy verified patch files and publish a per-seed manifest for Han's loader."""
    destination = Path(args.artifacts_root).resolve() / f"resnet-{attack}-seed{seed}"
    entries = []
    provenance = None
    for _, _, size, target in groups:
        evaluation, current = validate_group(args, seed, attack, size, target, checkpoint_hash)
        if provenance is not None and provenance != current:
            raise ValueError("Dataset provenance differs between repeated runs")
        provenance = current
        _, folder, _ = paths(args, seed, attack, size, target)
        name = f"size-{size}.pt" if target is None else f"target-{target}-size-{size}.pt"
        denominator = evaluation["clean_correct"] if target is None else evaluation["eligible_count"]
        entry = {"file": name, "size": size, "patch_size": size,
                 "location": [32 - size, 32 - size], "sha256": sha256(folder / "patch.pt"),
                 "learned_successes": evaluation["learned_successes"],
                 "random_successes": evaluation["random_successes"],
                 "learned_asr": evaluation["learned_asr"], "random_asr": evaluation["random_asr"],
                 "eligible_count": denominator}
        if target is not None:
            entry["target_class"] = target
        entries.append((entry, folder / "patch.pt"))
    manifest = {
        "source_model": "CIFAR-adapted ResNet-18", "source_checkpoint_sha256": checkpoint_hash,
        "seed": seed, "attack_type": attack,
        "pixel_space": "RGB float32 [0,1]; patch applied before model normalization",
        "placement": "fixed_bottom_right; location=(32-size, 32-size)",
        "optimization": {"optimizer": "Adam", "learning_rate": 0.05, "steps": 500,
                         "batch_size": 128, "seed": seed},
        "data": {"name": "official CIFAR-10", "train_count": 45000,
                 "validation_count": 5000, "provenance": {
                     "source": "official_cifar10", "archive_sha256": provenance["archive_sha256"],
                     "split_file_sha256": provenance["split_file_sha256"]}},
        "evaluation_scope": "FULL_VALIDATION (not official test)",
        "asr_denominator": ("Receiver model clean-correct images whose true label differs from target_class"
                            if attack == "targeted" else "Receiver model clean-correct images"),
        "patches": [entry for entry, _ in entries],
    }
    if destination.exists():
        existing = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        expected = {entry["file"]: entry for entry, _ in entries}
        old = existing.get("patches", [])
        if (any(existing.get(key) != value for key, value in manifest.items() if key != "patches")
                or not isinstance(old, list) or len({entry["file"] for entry in old}) != len(old)
                or any(expected.get(entry["file"]) != entry for entry in old)
                or any(not (destination / entry["file"]).is_file()
                       or sha256(destination / entry["file"]) != entry["sha256"] for entry in old)
                or any(path.name not in {*expected, "manifest.json"} for path in destination.iterdir())):
            raise FileExistsError(f"Existing export is incomplete or differs: {destination}")
        if existing == manifest:
            print(f"SKIP verified export: {destination}", flush=True)
            return
    else:
        destination.mkdir(parents=True, exist_ok=False)
    for entry, source in entries:
        target = destination / entry["file"]
        if target.exists():
            if sha256(target) != entry["sha256"]:
                raise FileExistsError(f"Existing patch differs: {target}")
            continue
        with source.open("rb") as source_file, target.open("xb") as target_file:
            shutil.copyfileobj(source_file, target_file)
        if sha256(target) != entry["sha256"]:
            raise RuntimeError(f"Export copy mismatch: {entry['file']}")
    temporary = destination / "manifest.json.tmp"
    with temporary.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(manifest, indent=2) + "\n")
    os.replace(temporary, destination / "manifest.json")
    print(f"EXPORTED {len(entries)} patches to {destination}", flush=True)


def write_summary(args, groups, checkpoint_hash):
    """Write exact white-box validation counts with repository-relative paths."""
    destination = Path(args.artifacts_root).resolve() / "resnet-seed-repeats-summary.csv"
    rows = []
    for seed, attack, size, target in groups:
        evaluation, _ = validate_group(args, seed, attack, size, target, checkpoint_hash)
        _, folder, _ = paths(args, seed, attack, size, target)
        rows.append({
            "seed": seed, "attack_type": attack, "patch_size": size,
            "target_class": "" if target is None else target,
            "learned_successes": evaluation["learned_successes"],
            "random_successes": evaluation["random_successes"],
            "eligible_count": (evaluation["clean_correct"] if target is None
                               else evaluation["eligible_count"]),
            "learned_asr": evaluation["learned_asr"],
            "random_asr": evaluation["random_asr"],
            "evaluation_scope": "FULL_VALIDATION",
            "result_directory": folder.relative_to(Path.cwd().resolve()).as_posix(),
            "artifact_file": ((Path(args.artifacts_root).resolve() /
                               f"resnet-{attack}-seed{seed}" /
                               (f"size-{size}.pt" if target is None
                                else f"target-{target}-size-{size}.pt"))
                              .relative_to(Path.cwd().resolve()).as_posix()),
        })
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    content = buffer.getvalue()
    if destination.exists():
        existing = list(csv.DictReader(io.StringIO(destination.read_bytes().decode("utf-8"))))
        expected = {(row["seed"], row["attack_type"], row["patch_size"], row["target_class"]): row
                    for row in csv.DictReader(io.StringIO(content))}
        if (len(existing) != len({(row["seed"], row["attack_type"], row["patch_size"],
                                  row["target_class"]) for row in existing})
                or any(expected.get((row["seed"], row["attack_type"], row["patch_size"],
                                     row["target_class"])) != row for row in existing)):
            raise FileExistsError(f"Existing summary differs: {destination}")
        if destination.read_bytes().decode("utf-8") == content:
            print(f"SKIP verified summary: {destination}", flush=True)
            return
    temporary = destination.with_suffix(".csv.tmp")
    with temporary.open("x", newline="", encoding="utf-8") as handle:
        handle.write(content)
    os.replace(temporary, destination)
    print(f"SUMMARY {len(rows)} validation rows: {destination}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    if not Path("scripts/run_resnet_seed_repeats.py").is_file():
        raise RuntimeError("Run from the repository root")
    groups = list(configurations(args))
    print(f"Python: {sys.executable}; {len(groups)} sequential configurations", flush=True)
    for seed, attack, size, target in groups:
        _, folder, _ = paths(args, seed, attack, size, target)
        print(f"PLAN seed={seed} attack={attack} size={size} target={target} "
              f"{'VERIFY EXISTING' if folder.exists() else 'NEW'}: {folder}", flush=True)
    if not args.execute:
        print("PLAN ONLY. Add --execute to train and export.", flush=True)
        return
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file() or not Path(args.data_root).is_dir():
        raise FileNotFoundError("Checkpoint or official CIFAR-10 data is missing")
    checkpoint_hash = sha256(checkpoint)
    if checkpoint_hash != EXPECTED_CHECKPOINT:
        raise ValueError("Victim checkpoint SHA-256 mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    print(f"GPU: {torch.cuda.get_device_name(0)}; victim SHA-256: {checkpoint_hash}", flush=True)
    for seed, attack, size, target in groups:
        _, folder, log = paths(args, seed, attack, size, target)
        if folder.exists():
            validate_group(args, seed, attack, size, target, checkpoint_hash)
        elif log.exists():
            raise FileExistsError(f"Log exists without a verified result: {log}")
    for index, (seed, attack, size, target) in enumerate(groups, 1):
        root, folder, log = paths(args, seed, attack, size, target)
        if folder.exists():
            print(f"[{index}/{len(groups)}] SKIP verified {folder}", flush=True)
            continue
        log.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-B", "-m", "scripts.run_untargeted_patch" if attack == "untargeted"
                   else "scripts.run_resnet_targeted_patch", "--mode", "full", "--device", "cuda",
                   "--patch-size", str(size), "--steps", "500", "--batch-size", "128",
                   "--learning-rate", "0.05", "--seed", str(seed), "--log-every", "25",
                   "--data-root", str(Path(args.data_root).resolve()), "--checkpoint", str(checkpoint),
                   "--output-dir", str(root)]
        if target is not None:
            command += ["--target-class", str(target)]
        print(f"[{index}/{len(groups)}] START {folder}", flush=True)
        with log.open("x", encoding="utf-8") as handle:
            handle.write("COMMAND: " + subprocess.list2cmdline(command) + "\n")
            handle.flush()
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace", bufsize=1,
                                  env=dict(os.environ, PYTHONUNBUFFERED="1")) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    handle.write(line)
                    handle.flush()
                status = process.wait()
        if status:
            raise RuntimeError(f"Run failed with exit {status}; inspect {log}")
        validate_group(args, seed, attack, size, target, checkpoint_hash)
        print(f"[{index}/{len(groups)}] VERIFIED {folder}", flush=True)
    for seed in args.seeds:
        for attack in ("untargeted", "targeted"):
            selected = [group for group in groups if group[0] == seed and group[1] == attack]
            export_seed(args, seed, attack, selected, checkpoint_hash)
    write_summary(args, groups, checkpoint_hash)
    print("DONE. Validation results only; transfer ASR requires receiver-model evaluation.", flush=True)


if __name__ == "__main__":
    main()
