"""Epoch-level reproducible VGG training and portable full-state checkpoints."""

import csv
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from datasets import CourseCIFAR10
from datasets.augmentation import AugmentedDataset
from evaluation.clean import ClassificationMetrics, evaluate_clean
from models import VGG16BN


ARCHITECTURE = {
    "name": "cifar10_vgg16_bn",
    "conv_blocks": [2, 2, 3, 3, 3],
    "channels": [64, 128, 256, 512, 512],
    "classifier": [512, 512, 512, 10],
    "dropout": 0.5,
    "initialization": "random",
}


@dataclass(frozen=True)
class TrainConfig:
    data_root: str
    output_dir: str
    device: str = "cuda"
    learning_rate: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 0.0005
    batch_size: int = 128
    max_epochs: int = 100
    seed: int = 42
    num_workers: int = 0
    num_threads: int = 4
    deterministic: bool = True
    log_every: int = 50

    def __post_init__(self):
        if self.batch_size < 2 or self.max_epochs < 1 or self.num_threads < 1:
            raise ValueError("batch_size >= 2, max_epochs >= 1 and num_threads >= 1 required")
        if self.num_workers < 0 or self.log_every < 0 or self.seed < 0:
            raise ValueError("num_workers, log_every and seed must be nonnegative")
        if (not all(math.isfinite(x) for x in
                    (self.learning_rate, self.momentum, self.weight_decay))
                or self.learning_rate <= 0 or not 0 <= self.momentum < 1
                or self.weight_decay < 0):
            raise ValueError("Invalid SGD hyperparameters")
        if self.device not in ("cpu", "cuda", "mps"):
            raise ValueError("device must be cpu, cuda or mps")


def seed_everything(seed: int, deterministic: bool = True) -> None:
    # Must precede the first CUDA/cuBLAS operation in this process.
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_datasets(root: str):
    train = CourseCIFAR10(root, "train")
    val = CourseCIFAR10(root, "val")
    if (len(train), len(val)) != (45000, 5000):
        raise ValueError("Expected the original 45,000 train / 5,000 validation split")
    return AugmentedDataset(train), val


def make_loader(dataset, config: TrainConfig, *, training: bool, epoch: int):
    # Fresh epoch-specific generators avoid relying on a previously iterated
    # loader when resuming. Workers restart each epoch with reproducible seeds.
    generator = torch.Generator().manual_seed(config.seed + epoch * 2 + int(training))
    if training and len(dataset) % config.batch_size == 1:
        raise ValueError("Choose a batch size whose last batch is not one (VGG BatchNorm)")
    return DataLoader(
        dataset, batch_size=config.batch_size, shuffle=training, drop_last=False,
        num_workers=config.num_workers, pin_memory=config.device == "cuda",
        worker_init_fn=seed_worker, generator=generator,
    )


def train_one_epoch(model, loader, optimizer, device, *, log_every=0) -> ClassificationMetrics:
    model.train()
    total_loss = 0.0
    correct = 0
    count = 0
    for step, (images, labels) in enumerate(loader, start=1):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = nn.functional.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at batch {step}")
        loss.backward()
        # Infinity leaves gradients unclipped, but raises on NaN/Inf gradients.
        nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += (logits.detach().argmax(1) == labels).sum().item()
        count += len(labels)
        if log_every and step % log_every == 0:
            print(f"  batch={step}/{len(loader)} loss={total_loss / count:.6f} "
                  f"accuracy={correct / count:.4%}", flush=True)
    if not count:
        raise ValueError("Cannot train on an empty loader")
    return ClassificationMetrics(total_loss / count, correct / count, count)


def make_optimizer_scheduler(model, config: TrainConfig):
    optimizer = torch.optim.SGD(
        model.parameters(), lr=config.learning_rate, momentum=config.momentum,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.max_epochs, eta_min=0.0,
    )
    return optimizer, scheduler


def preprocessing_metadata(model):
    return {
        "input_shape": [3, 32, 32], "input_range": [0.0, 1.0],
        "normalization": "inside_model",
        "mean": model.preprocess.mean.detach().cpu().flatten().tolist(),
        "std": model.preprocess.std.detach().cpu().flatten().tolist(),
        "train_augmentation": {"random_crop": 32, "padding": 4, "flip_probability": 0.5},
        "validation_augmentation": None,
    }


def capture_rng_state():
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state):
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32),
                         *numpy_state[2:]))
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Exact CUDA RNG resume requires the same GPU count")
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, model, optimizer, scheduler, config, *, epoch, best_accuracy, history):
    """Save completed-epoch state AFTER scheduler.step(), using atomic replacement."""
    state = {
        "format_version": 1, "architecture": ARCHITECTURE,
        "epoch": epoch, "best_val_accuracy": best_accuracy,
        "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(), "config": asdict(config),
        "preprocessing": preprocessing_metadata(model), "history": history,
        "rng_state": capture_rng_state(),
        "environment": {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
                        "cuda_runtime": torch.version.cuda,
                        "device": str(next(model.parameters()).device)},
    }
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, *, config=None, restore_rng=False):
    """Load tensor/primitive state with weights_only=True; no pickled model objects.

    Architecture is fixed to this CIFAR VGG. With config supplied, optimization,
    schedule and reproducibility settings must match the saved experiment.
    Storage paths/device may differ for inspection; exact reproducibility still
    requires unchanged data, software and compute environment.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["format_version"] != 1 or state["architecture"] != ARCHITECTURE:
        raise ValueError("Unsupported checkpoint format or VGG architecture")
    if state["preprocessing"] != preprocessing_metadata(model):
        raise ValueError("Checkpoint preprocessing does not match the model")
    if config is not None:
        keys = ("learning_rate", "momentum", "weight_decay", "batch_size", "max_epochs",
                "seed", "num_workers", "num_threads", "deterministic")
        mismatches = [key for key in keys if state["config"][key] != getattr(config, key)]
        if mismatches:
            raise ValueError(f"Resume configuration differs: {', '.join(mismatches)}")
    model.load_state_dict(state["model_state"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer_state"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler_state"])
    if restore_rng:
        restore_rng_state(state["rng_state"])
    return state


def write_history(output_dir, history):
    temporary = output_dir / "metrics.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(output_dir / "metrics.csv")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def run_training(config: TrainConfig, *, run_epochs=None, resume=None):
    """Run at most run_epochs additional epochs, never past max_epochs."""
    if run_epochs is not None and run_epochs < 1:
        raise ValueError("run_epochs must be positive")
    output = Path(config.output_dir).expanduser().resolve()
    if resume is None and output.exists() and any(output.iterdir()):
        raise ValueError("Output directory is nonempty; use a new directory or --resume")
    if resume is not None and Path(resume).resolve().parent != output:
        raise ValueError("Resume in the checkpoint directory to preserve its best.pt")
    torch.set_num_threads(config.num_threads)
    seed_everything(config.seed, config.deterministic)
    device = torch.device(config.device)
    train, val = build_datasets(config.data_root)
    model = VGG16BN().to(device)
    optimizer, scheduler = make_optimizer_scheduler(model, config)
    history, start, best_accuracy = [], 0, -1.0
    if resume is not None:
        state = load_checkpoint(resume, model, optimizer, scheduler, config=config, restore_rng=True)
        history, start, best_accuracy = state["history"], state["epoch"], state["best_val_accuracy"]
    stop = min(config.max_epochs, start + (run_epochs or config.max_epochs))
    if start >= stop:
        raise ValueError("Checkpoint has already reached max_epochs")
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    print(f"device={device}; train={len(train)}; val={len(val)}; "
          f"epochs={start + 1}..{stop}; cosine_T_max={config.max_epochs}", flush=True)
    for epoch in range(start + 1, stop + 1):
        train_loader = make_loader(train, config, training=True, epoch=epoch)
        val_loader = make_loader(val, config, training=False, epoch=epoch)
        synchronize(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        began = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, log_every=config.log_every)
        synchronize(device)
        train_seconds = time.perf_counter() - began
        val_metrics = evaluate_clean(model, val_loader, device)
        synchronize(device)
        seconds = time.perf_counter() - began
        scheduler.step()
        row = {
            "epoch": epoch, "train_loss": train_metrics.loss,
            "train_accuracy": train_metrics.accuracy, "train_samples": train_metrics.num_samples,
            "val_loss": val_metrics.loss, "val_accuracy": val_metrics.accuracy,
            "val_samples": val_metrics.num_samples, "lr": learning_rate,
            "next_lr": optimizer.param_groups[0]["lr"],
            "train_seconds": train_seconds, "val_seconds": seconds - train_seconds,
            "epoch_seconds": seconds,
            "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20
            if device.type == "cuda" else None,
            "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20
            if device.type == "cuda" else None,
        }
        history.append(row)
        improved = val_metrics.accuracy > best_accuracy
        best_accuracy = max(best_accuracy, val_metrics.accuracy)
        for name in (("last.pt", "best.pt") if improved else ("last.pt",)):
            save_checkpoint(output / name, model, optimizer, scheduler, config,
                            epoch=epoch, best_accuracy=best_accuracy, history=history)
        write_history(output, history)
        print(json.dumps(row), flush=True)
    return history
