"""Run one fixed-location ResNet targeted patch experiment on official CIFAR-10."""

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from attacks.targeted import freeze_classifier, optimize_targeted_patch
from evaluation.targeted import evaluate_targeted
from models.resnet import CIFARResNet18
from scripts.run_untargeted_patch import load_official_splits, load_victim_checkpoint
from scripts.train_resnet import seed_everything


@dataclass(frozen=True)
class TargetedConfig:
    data_root: str
    checkpoint: str
    output_dir: str
    mode: str
    device: str
    target_class: int
    patch_size: int
    batch_size: int = 128
    steps: int = 500
    learning_rate: float = 0.05
    seed: int = 42
    log_every: int = 25
    eval_batches: int | None = None

    def __post_init__(self):
        if any(not value.strip() for value in (self.data_root, self.checkpoint, self.output_dir)):
            raise ValueError("Data root, checkpoint and output directory must be nonempty")
        if self.mode not in ("smoke", "full") or self.device not in ("cpu", "cuda", "mps"):
            raise ValueError("Choose a valid mode and device")
        if type(self.target_class) is not int or not 0 <= self.target_class <= 9:
            raise ValueError("target_class must be an integer in [0, 9]")
        if type(self.patch_size) is not int or self.patch_size not in (3, 5, 7, 16):
            raise ValueError("patch_size must be 3, 5, 7 or 16")
        if self.batch_size < 1 or self.steps < 1 or self.seed < 0 or self.log_every < 1:
            raise ValueError("Batch size, steps and log interval must be positive; seed must be nonnegative")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if self.mode == "smoke":
            if self.steps >= 500 or self.eval_batches is None or self.eval_batches < 1:
                raise ValueError("Smoke mode requires fewer than 500 steps and positive eval-batches")
        elif self.steps != 500 or self.eval_batches is not None:
            raise ValueError("Full mode requires 500 steps and the complete validation split")


def parse_args(argv=None) -> TargetedConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), required=True)
    parser.add_argument("--target-class", type=int, required=True)
    parser.add_argument("--patch-size", type=int, choices=(3, 5, 7, 16), required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--eval-batches", type=int)
    try:
        return TargetedConfig(**vars(parser.parse_args(argv)))
    except ValueError as exc:
        parser.error(str(exc))


def non_target_subset(dataset, target_class):
    """Select training rows whose true label differs from the target."""
    indices = np.flatnonzero(np.asarray(dataset.labels) != target_class).tolist()
    if not indices:
        raise ValueError("No non-target training images are available")
    return Subset(dataset, indices)


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run_experiment(config: TargetedConfig):
    """Optimize on non-target training images and evaluate on held-out validation."""
    run_dir = (Path(config.output_dir).expanduser().resolve() / config.mode
               / f"target-{config.target_class}-size-{config.patch_size}")
    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device is unavailable")
    if config.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS device is unavailable")

    seed_everything(config.seed)
    device = torch.device(config.device)
    train, val = load_official_splits(config.data_root)
    training = non_target_subset(train, config.target_class)
    train_loader = DataLoader(
        training, batch_size=config.batch_size, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(config.seed), pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(val, batch_size=config.batch_size, shuffle=False, num_workers=0)
    if config.mode == "smoke" and config.eval_batches >= len(val_loader):
        raise ValueError("Smoke eval-batches must exclude part of the validation split")

    model = CIFARResNet18()
    checkpoint = load_victim_checkpoint(config.checkpoint, model, train.provenance)
    freeze_classifier(model.to(device))
    location = (32 - config.patch_size, 32 - config.patch_size)
    initial = torch.rand(
        3, config.patch_size, config.patch_size,
        generator=torch.Generator().manual_seed(config.seed),
    ).to(device)
    random_patch = initial.detach().clone()
    patch = nn.Parameter(initial.clone())
    scope = "SMOKE_PARTIAL" if config.mode == "smoke" else "FULL_VALIDATION"
    run_dir.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    print(f"{scope}: target={config.target_class} size={config.patch_size} "
          f"steps={config.steps} non-target training images={len(training)}", flush=True)

    def report_progress(row, _patch, _optimizer):
        step = row["step"]
        if step == 1 or step % config.log_every == 0 or step == config.steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = perf_counter() - started
            throughput = row["samples_seen"] / max(elapsed, 1e-9)
            eta = elapsed / step * (config.steps - step)
            print(f"\rstep {step}/{config.steps} images/s={throughput:.1f} "
                  f"elapsed={elapsed:.1f}s ETA={eta:.1f}s "
                  f"target_loss={row['targeted_loss']:.4f}", end="\n" if step == config.steps else "", flush=True)

    history = optimize_targeted_patch(
        model, train_loader, patch, target_class=config.target_class,
        location=location, steps=config.steps, learning_rate=config.learning_rate,
        device=device, log_every=0, on_step=report_progress,
    )
    evaluation_loader = islice(val_loader, config.eval_batches) if config.mode == "smoke" else val_loader
    metrics, _records = evaluate_targeted(
        model, evaluation_loader, patch, random_patch,
        target_class=config.target_class, location=location, device=device,
    )
    if config.mode == "full" and metrics["total_samples"] != len(val):
        raise RuntimeError("Full mode did not evaluate the complete validation split")
    elapsed = perf_counter() - started
    evaluation = {
        "scope": scope, "target_class": config.target_class,
        "total_samples": metrics["total_samples"],
        "clean_correct": metrics["clean_correct"],
        "clean_accuracy": metrics["clean_accuracy"],
        "learned_successes": metrics["learned"].numerator,
        "random_successes": metrics["random"].numerator,
        "eligible_count": metrics["learned"].denominator,
        "learned_asr": metrics["learned"].asr,
        "random_asr": metrics["random"].asr,
        "validation_batches": config.eval_batches if config.mode == "smoke" else len(val_loader),
        "elapsed_seconds": elapsed,
    }
    if metrics["learned"].denominator != metrics["random"].denominator:
        raise RuntimeError("Learned and random patches must share an ASR denominator")
    patch_path = run_dir / "patch.pt"
    torch.save({
        "learned_patch": patch.detach().cpu().clone(),
        "random_patch": random_patch.cpu(),
        "location": location,
        "patch_size": config.patch_size,
        "target_class": config.target_class,
        "checkpoint_sha256": checkpoint["sha256"],
    }, patch_path)
    with (run_dir / "optimization.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    (run_dir / "evaluation.json").write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps({
        "configuration": asdict(config), "checkpoint": checkpoint,
        "dataset_provenance": train.provenance,
        "non_target_training_samples": len(training), "location": location,
        "optimizer": "Adam", "scope": scope,
    }, indent=2) + "\n", encoding="utf-8")
    (run_dir / "manifest.json").write_text(json.dumps({
        "patches": [{"file": "patch.pt", "size": config.patch_size,
                     "target_class": config.target_class, "sha256": sha256_file(patch_path)}],
        "placement": {"policy": "fixed_bottom_right", "location": location},
        "optimization": {"optimizer": "Adam", "learning_rate": config.learning_rate,
                         "batch_size": config.batch_size, "steps": config.steps, "seed": config.seed},
        "dataset_provenance": {"source": "official_cifar10",
                               "archive_sha256": train.provenance["archive_sha256"],
                               "split_file_sha256": train.provenance["split_file_sha256"]},
        "victim": {"architecture": checkpoint["architecture"],
                   "best_checkpoint_sha256": checkpoint["sha256"]},
        "evaluation_scope": scope,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"{scope}: elapsed={elapsed:.1f}s; clean-correct={metrics['clean_correct']}/"
          f"{metrics['total_samples']}; eligible={evaluation['eligible_count']}; "
          f"learned ASR={evaluation['learned_asr']}; random ASR={evaluation['random_asr']}", flush=True)
    return run_dir, evaluation


def main(argv=None):
    run_experiment(parse_args(argv))


if __name__ == "__main__":
    main()
