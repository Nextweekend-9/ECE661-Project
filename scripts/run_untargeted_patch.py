"""Run one fixed-location ResNet untargeted patch experiment on CIFAR-10."""

import argparse
from dataclasses import asdict, dataclass
import csv
import hashlib
from itertools import islice
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

from attacks.train_untargeted import train_untargeted_patch
from datasets.official_cifar10 import CLASS_NAMES, OfficialCIFAR10, sha256
from evaluation.untargeted import evaluate_untargeted
from models.resnet import CIFARResNet18
from scripts.train_resnet import preprocessing_metadata


@dataclass(frozen=True)
class PatchConfig:
    data_root: str
    checkpoint: str
    output_dir: str
    mode: str
    device: str
    patch_size: int
    batch_size: int = 128
    steps: int = 500
    learning_rate: float = 0.05
    seed: int = 42
    log_every: int = 50
    eval_batches: int | None = None

    def __post_init__(self):
        if any(not path.strip() for path in (self.data_root, self.checkpoint, self.output_dir)):
            raise ValueError("Data root, checkpoint and output directory must be nonempty")
        if self.mode not in ("smoke", "full") or self.device not in ("cpu", "cuda", "mps"):
            raise ValueError("Choose a valid mode and device")
        if self.patch_size not in (3, 5, 7, 16):
            raise ValueError("Patch size must be 3, 5, 7 or 16")
        if self.batch_size <= 0 or self.log_every <= 0 or self.steps <= 0:
            raise ValueError("Batch size, log interval and steps must be positive")
        if not 0 < self.learning_rate < float("inf"):
            raise ValueError("Learning rate must be finite and positive")
        if self.mode == "smoke":
            if self.steps >= 500 or self.eval_batches is None or self.eval_batches <= 0:
                raise ValueError("Smoke mode requires fewer than 500 steps and positive eval-batches")
        elif self.steps != 500 or self.eval_batches is not None:
            raise ValueError("Full mode requires 500 steps and the complete validation split")


def parse_args(argv=None) -> PatchConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), required=True)
    parser.add_argument("--patch-size", type=int, choices=(3, 5, 7, 16), required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-batches", type=int)
    args = parser.parse_args(argv)
    try:
        return PatchConfig(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))


def load_official_splits(root):
    train = OfficialCIFAR10(root, "train")
    val = OfficialCIFAR10(root, "val")
    if (len(train), len(val)) != (45000, 5000):
        raise ValueError("Expected the official 45,000/5,000 train/validation split")
    if tuple(train.classes) != CLASS_NAMES or tuple(val.classes) != CLASS_NAMES:
        raise ValueError("Official CIFAR-10 class ordering changed")
    if train.provenance != val.provenance:
        raise ValueError("Train and validation dataset provenance differ")
    if np.intersect1d(train.indices, val.indices).size:
        raise ValueError("Train and validation indices overlap")
    return train, val


def sha256_file(path):
    # Delegates to the chunked implementation in datasets.official_cifar10:
    # hashlib.file_digest needs Python 3.11+, and this script has to run on
    # 3.10 runtimes (Colab, and the test environment). Same digest.
    return sha256(path)


def load_victim_checkpoint(path, model, provenance):
    """Load a trusted local best checkpoint with strict metadata and key checks."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("Checkpoint must contain a state dictionary")
    if (state.get("format_version") != 1
            or state.get("architecture") != "cifar_adapted_torchvision_resnet18"
            or state.get("weight_source") != "random_initialization"):
        raise ValueError("Checkpoint format, architecture or weight source mismatch")
    if state.get("preprocessing") != preprocessing_metadata(model):
        raise ValueError("Checkpoint preprocessing mismatch")
    dataset = state.get("dataset")
    if not isinstance(dataset, dict) or (
        dataset.get("source") != "official_cifar10"
        or dataset.get("class_names") != list(CLASS_NAMES)
        or dataset.get("archive_sha256") != provenance.get("archive_sha256")
        or dataset.get("split_sha256") != provenance.get("split_file_sha256")
        or dataset.get("train_size") != 45000
        or dataset.get("val_size") != 5000
    ):
        raise ValueError("Checkpoint official dataset provenance mismatch")
    config = state.get("config")
    epoch = state.get("epoch")
    best_epoch = state.get("best_epoch")
    accuracy = state.get("best_val_accuracy")
    if (not isinstance(config, dict) or config.get("mode") != "full"
            or type(config.get("epochs")) is not int
            or type(epoch) is not int or type(best_epoch) is not int
            or epoch != best_epoch or not 1 <= epoch <= config.get("epochs", 0)
            or not isinstance(accuracy, (int, float)) or not 0 <= accuracy <= 1):
        raise ValueError("Checkpoint must be a completed full-run best epoch")
    model.load_state_dict(state["model_state"], strict=True)
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("Checkpoint model weights must be finite")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    return {
        "sha256": sha256_file(path),
        "architecture": state["architecture"],
        "epoch": epoch,
        "best_val_accuracy": accuracy,
        "weight_source": state["weight_source"],
    }


def run_experiment(config: PatchConfig):
    """Train on official train only and evaluate once on official validation."""
    run_dir = Path(config.output_dir).expanduser().resolve() / config.mode / f"size-{config.patch_size}"
    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device is unavailable")
    if config.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS device is unavailable")

    train, val = load_official_splits(config.data_root)
    train_loader = DataLoader(
        train, batch_size=config.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(config.seed), num_workers=0,
    )
    val_loader = DataLoader(val, batch_size=config.batch_size, shuffle=False, num_workers=0)
    if config.mode == "smoke" and config.eval_batches >= len(val_loader):
        raise ValueError("Smoke eval-batches must exclude part of the validation split")

    model = CIFARResNet18()
    checkpoint_identity = load_victim_checkpoint(config.checkpoint, model, train.provenance)
    device = torch.device(config.device)
    model.to(device)
    location = (32 - config.patch_size, 32 - config.patch_size)
    scope = "SMOKE_PARTIAL" if config.mode == "smoke" else "FULL_VALIDATION"
    run_dir.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    print(f"{scope}: training patch size {config.patch_size} for {config.steps} steps", flush=True)
    result = train_untargeted_patch(
        model, train_loader, patch_size=config.patch_size, device=device,
        location=location, steps=config.steps, learning_rate=config.learning_rate,
        seed=config.seed, log_every=config.log_every,
    )
    evaluation_loader = islice(val_loader, config.eval_batches) if config.mode == "smoke" else val_loader
    metrics = evaluate_untargeted(
        model, evaluation_loader, result.learned_patch, result.random_patch,
        location=location, device=device,
    )
    metrics.update({"scope": scope, "validation_batches": config.eval_batches if config.mode == "smoke" else len(val_loader)})
    elapsed = perf_counter() - start
    torch.save({
        "learned_patch": result.learned_patch.cpu(),
        "random_patch": result.random_patch.cpu(),
        "location": location,
        "patch_size": config.patch_size,
        "checkpoint_sha256": checkpoint_identity["sha256"],
    }, run_dir / "patch.pt")
    with (run_dir / "optimization.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result.history[0]))
        writer.writeheader()
        writer.writerows(result.history)
    (run_dir / "evaluation.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps({
        "configuration": asdict(config),
        "checkpoint": checkpoint_identity,
        "dataset_provenance": train.provenance,
        "location": location,
        "scope": scope,
        "environment": {
            "python": sys.version.split()[0],
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "numpy": np.__version__,
            "cuda_runtime": torch.version.cuda,
        },
    }, indent=2) + "\n", encoding="utf-8")
    print(f"{scope}: elapsed {elapsed:.1f}s; clean-correct {metrics['clean_correct']}/{metrics['total_samples']}; "
          f"learned ASR {metrics['learned_asr']}; random ASR {metrics['random_asr']}", flush=True)
    return run_dir, metrics


def main(argv=None):
    run_experiment(parse_args(argv))


if __name__ == "__main__":
    main()
