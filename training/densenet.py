"""From-scratch CIFAR-10 training for the DenseNet-BC baseline.

Deliberately mirrors the recipe in `training/vgg.py` (Felix Xu's VGG16-BN
baseline) -- same optimizer, schedule, augmentation, batch size, epoch budget
and seed -- so the three architectures in the transfer study differ in
architecture rather than in training protocol.

Data comes from `datasets.official_cifar10.OfficialCIFAR10`, the shared
official-source split, so the model never sees its own validation images.
That is the point of training from scratch here: the previously used
third-party pretrained checkpoint had been fit on all 50,000 official
training images, which includes whatever subset we designate as validation.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from datasets.augmentation import AugmentedDataset
from datasets.official_cifar10 import OfficialCIFAR10

ARCHITECTURE = {
    "name": "cifar10_densenet_bc",
    "growth_rate": 12,
    "block_config": [6, 12, 24, 16],
    "num_init_features": 24,
    "bn_size": 4,
    "compression": 0.5,
    "stem": "3x3 stride-1 conv, no BatchNorm/ReLU/max-pool before denseblock1",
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
    num_workers: int = 2
    deterministic: bool = True
    log_every: int = 50

    def __post_init__(self):
        if self.batch_size < 2 or self.max_epochs < 1:
            raise ValueError("batch_size >= 2 and max_epochs >= 1 required")
        if self.num_workers < 0 or self.log_every < 0 or self.seed < 0:
            raise ValueError("num_workers, log_every and seed must be non-negative")
        if self.learning_rate <= 0 or not 0 <= self.momentum < 1 or self.weight_decay < 0:
            raise ValueError("invalid SGD hyperparameters")
        if self.device not in ("cpu", "cuda", "mps"):
            raise ValueError("device must be cpu, cuda or mps")


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed every RNG. Must run before the first CUDA operation."""
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # warn_only: some DenseNet backward kernels have no deterministic variant;
    # we prefer a warning over aborting a long run.
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_datasets(data_root: str):
    """Augmented training split and unaugmented validation split."""
    train = OfficialCIFAR10(data_root, "train")
    val = OfficialCIFAR10(data_root, "val")
    if (len(train), len(val)) != (45000, 5000):
        raise ValueError("expected the shared 45,000 / 5,000 official split")
    return AugmentedDataset(train), val


def make_loader(dataset, config: TrainConfig, *, training: bool, epoch: int) -> DataLoader:
    generator = torch.Generator().manual_seed(config.seed + epoch * 2 + int(training))
    if training and len(dataset) % config.batch_size == 1:
        raise ValueError("choose a batch size whose last training batch is not size 1 (BatchNorm)")
    return DataLoader(
        dataset, batch_size=config.batch_size, shuffle=training, drop_last=False,
        num_workers=config.num_workers, pin_memory=config.device == "cuda",
        worker_init_fn=seed_worker, generator=generator,
    )


def make_optimizer_scheduler(model, config: TrainConfig):
    optimizer = torch.optim.SGD(
        model.parameters(), lr=config.learning_rate,
        momentum=config.momentum, weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.max_epochs, eta_min=0.0,
    )
    return optimizer, scheduler


def train_one_epoch(model, loader, optimizer, device, *, log_every=0):
    model.train()
    total_loss, correct, count = 0.0, 0, 0
    for step, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = nn.functional.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        count += len(labels)
        if log_every and step % log_every == 0:
            print(f"    step {step:>4}  loss {loss.item():.4f}", flush=True)
    return total_loss / count, correct / count


@torch.no_grad()
def evaluate(model, loader, device):
    """Validation loss and accuracy. Restores the model's training mode."""
    was_training = model.training
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    try:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += nn.functional.cross_entropy(logits, labels, reduction="sum").item()
            correct += (logits.argmax(1) == labels).sum().item()
            count += len(labels)
        if count == 0:
            raise ValueError("cannot evaluate an empty loader")
        return total_loss / count, correct / count
    finally:
        model.train(was_training)


def run_training(config: TrainConfig, *, resume: bool = False):
    """Train from random initialization and keep the best-on-validation weights.

    Args:
        config: Training configuration.
        resume: Continue from `<output_dir>/last.pt` if it exists. Resumption
            is per-epoch: an epoch interrupted partway through is redone. The
            optimizer, scheduler, epoch counter and history are restored
            exactly; augmentation RNG is not, so a resumed run is not
            bit-identical to an uninterrupted one.
    """
    from models.densenet import MEAN, STD, DenseNet121CIFAR10

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(config.seed, config.deterministic)
    device = torch.device(config.device)

    train_dataset, val_dataset = build_datasets(config.data_root)
    val_loader = make_loader(val_dataset, config, training=False, epoch=0)

    model = DenseNet121CIFAR10(pretrained=False).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    optimizer, scheduler = make_optimizer_scheduler(model, config)
    provenance = json.loads((Path(config.data_root) / "provenance.json").read_text())

    history = []
    best_accuracy = 0.0
    start_epoch = 0
    resume_path = output_dir / "last.pt"
    if resume and resume_path.is_file():
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        history = checkpoint["history"]
        best_accuracy = checkpoint["best_accuracy"]
        start_epoch = checkpoint["epoch"] + 1
        print(
            f"Resuming from epoch {start_epoch} "
            f"(best validation accuracy so far {best_accuracy:.4f})"
        )
        if start_epoch >= config.max_epochs:
            print("Nothing to do: the checkpoint already covers max_epochs.")
            return best_accuracy, history
    elif resume:
        print(f"No checkpoint at {resume_path}; starting from scratch.")

    for epoch in range(start_epoch, config.max_epochs):
        started = time.time()
        train_loader = make_loader(train_dataset, config, training=True, epoch=epoch)
        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, optimizer, device, log_every=config.log_every,
        )
        val_loss, val_accuracy = evaluate(model, val_loader, device)
        scheduler.step()

        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
            "val_loss": val_loss, "val_accuracy": val_accuracy,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": round(time.time() - started, 1),
        })
        metadata = {
            "architecture": ARCHITECTURE,
            "config": asdict(config),
            "normalization": {"mean": list(MEAN), "std": list(STD)},
            "input_contract": {"shape": [3, 32, 32], "range": [0.0, 1.0],
                               "note": "raw pixels; normalization happens inside the model"},
            "dataset_provenance": provenance,
            "torch_version": torch.__version__,
        }
        marker = ""
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            marker = "  <- best"
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_accuracy": val_accuracy,
                **metadata,
            }, output_dir / "best.pt")

        # Full state for resumption, rewritten every epoch.
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch,
            "val_accuracy": val_accuracy,
            "best_accuracy": best_accuracy,
            "history": history,
            **metadata,
        }, output_dir / "last.pt")
        print(
            f"epoch {epoch:>3}/{config.max_epochs}  "
            f"train {train_loss:.4f}/{train_accuracy:.4f}  "
            f"val {val_loss:.4f}/{val_accuracy:.4f}{marker}", flush=True,
        )
        (output_dir / "history.json").write_text(json.dumps(history, indent=2))

    print(f"\nBest validation accuracy: {best_accuracy:.4f}")
    print(f"Checkpoint: {output_dir / 'best.pt'}")
    return best_accuracy, history
