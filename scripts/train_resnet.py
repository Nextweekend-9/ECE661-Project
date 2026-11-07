"""Train the CIFAR-10 ResNet-18 on the verified official train/validation split."""

import argparse
from dataclasses import asdict, dataclass
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

from datasets.augmentation import AugmentedDataset
from datasets.official_cifar10 import CLASS_NAMES, OfficialCIFAR10
from evaluation.clean import evaluate_clean
from models.resnet import CIFARResNet18
from training.resnet import train_one_epoch


@dataclass(frozen=True)
class TrainConfig:
    data_root: str
    output_dir: str
    mode: str
    device: str
    epochs: int = 100
    batch_size: int = 64
    learning_rate: float = 0.05
    momentum: float = 0.9
    weight_decay: float = 0.0005
    seed: int = 42
    num_workers: int = 0
    log_every: int = 50
    train_batches: int | None = None
    val_batches: int | None = None
    run_epochs: int | None = None
    resume: bool = False

    def __post_init__(self):
        if not self.data_root.strip() or not self.output_dir.strip():
            raise ValueError("Data root and output directory must be nonempty")
        if self.mode not in ("smoke", "full") or self.device not in ("cpu", "cuda", "mps"):
            raise ValueError("Choose a valid mode and device")
        if (self.epochs < 1 or self.batch_size < 1 or self.seed < 0
                or self.num_workers < 0 or self.log_every < 1):
            raise ValueError("Epochs, batch size and log interval must be positive")
        if (not all(math.isfinite(value) for value in
                    (self.learning_rate, self.momentum, self.weight_decay))
                or not 0 < self.learning_rate or not 0 <= self.momentum < 1
                or not 0 <= self.weight_decay):
            raise ValueError("Invalid SGD hyperparameters")
        if self.run_epochs is not None and not 1 <= self.run_epochs <= self.epochs:
            raise ValueError("run-epochs must be between 1 and total epochs")
        if self.mode == "smoke":
            if (self.run_epochs is None or self.train_batches is None or self.val_batches is None
                    or self.train_batches < 1 or self.val_batches < 1):
                raise ValueError("Smoke mode requires positive run-epochs, train-batches and val-batches")
            if self.num_workers != 0:
                raise ValueError("Smoke mode requires num-workers=0 to bound dataset reads")
        elif self.train_batches is not None or self.val_batches is not None:
            raise ValueError("Batch limits are only allowed in smoke mode")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--train-batches", type=int)
    parser.add_argument("--val-batches", type=int)
    parser.add_argument("--run-epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    try:
        return TrainConfig(**vars(parser.parse_args(argv)))
    except ValueError as exc:
        parser.error(str(exc))


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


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
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA RNG resume requires the same available GPU count")
        torch.cuda.set_rng_state_all(state["cuda"])


def preprocessing_metadata(model):
    return {
        "input_shape": [3, 32, 32], "input_range": [0.0, 1.0],
        "normalization": "inside_model",
        "mean": model.mean.detach().cpu().flatten().tolist(),
        "std": model.std.detach().cpu().flatten().tolist(),
        "train_augmentation": {"crop": 32, "padding": 4, "horizontal_flip_probability": 0.5},
        "validation_augmentation": None,
    }


def checkpoint_state(model, optimizer, scheduler, config, dataset_metadata, epoch, best_accuracy,
                     best_epoch, history):
    return {
        "format_version": 1, "architecture": "cifar_adapted_torchvision_resnet18",
        "weight_source": "random_initialization", "epoch": epoch,
        "best_val_accuracy": best_accuracy, "best_epoch": best_epoch,
        "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(), "config": asdict(config),
        "dataset": dataset_metadata, "preprocessing": preprocessing_metadata(model),
        "history": history, "rng_state": capture_rng_state(),
        "environment": {
            "python": sys.version.split()[0], "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__), "numpy": np.__version__,
            "cuda_runtime": torch.version.cuda, "device": str(next(model.parameters()).device),
        },
    }


def save_checkpoint(path, state):
    """Replace a completed-epoch checkpoint after writing its temporary file."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(path, model, optimizer, scheduler, config, dataset_metadata):
    """Restore only matching tensor/primitive state from a trusted local run."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != 1 or state.get("architecture") != "cifar_adapted_torchvision_resnet18":
        raise ValueError("Checkpoint architecture or format does not match ResNet training")
    if state.get("dataset") != dataset_metadata or state.get("preprocessing") != preprocessing_metadata(model):
        raise ValueError("Checkpoint dataset or preprocessing does not match this run")
    excluded = {"run_epochs", "resume"}
    expected = {key: value for key, value in asdict(config).items() if key not in excluded}
    saved = {key: value for key, value in state["config"].items() if key not in excluded}
    if saved != expected:
        raise ValueError("Checkpoint training configuration does not match this run")
    model.load_state_dict(state["model_state"], strict=True)
    optimizer.load_state_dict(state["optimizer_state"])
    scheduler.load_state_dict(state["scheduler_state"])
    restore_rng_state(state["rng_state"])
    return state


def load_datasets(root):
    train = OfficialCIFAR10(root, "train")
    val = OfficialCIFAR10(root, "val")
    if (len(train), len(val)) != (45000, 5000):
        raise ValueError("Expected the official 45,000/5,000 train/validation split")
    if tuple(train.classes) != CLASS_NAMES or tuple(val.classes) != CLASS_NAMES:
        raise ValueError("Official CIFAR-10 class order changed")
    if train.provenance != val.provenance:
        raise ValueError("Train and validation provenance differ")
    return train, val


def seed_worker(_worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_loader(dataset, config, epoch, training):
    generator = torch.Generator().manual_seed(config.seed + 2 * epoch + int(training))
    return DataLoader(
        dataset, batch_size=config.batch_size, shuffle=training, drop_last=False,
        num_workers=config.num_workers, pin_memory=config.device == "cuda",
        worker_init_fn=seed_worker, generator=generator,
    )


def progress_batches(loader, limit, epoch, epochs, log_every):
    """Report completed batch counts in one updating terminal line."""
    total = min(len(loader), limit) if limit is not None else len(loader)
    started = time.perf_counter()
    processed = 0
    for index, batch in enumerate(islice(loader, total), start=1):
        yield batch
        processed += len(batch[1])
        if index % log_every == 0 or index == total:
            throughput = processed / max(time.perf_counter() - started, 1e-9)
            print(f"\rEpoch {epoch}/{epochs} batch {index}/{total} "
                  f"images/s={throughput:.1f}", end="", flush=True)
    print(flush=True)


def run_training(config):
    """Execute an explicitly selected full run or bounded partial smoke run."""
    run_dir = Path(config.output_dir).expanduser().resolve() / config.mode
    checkpoint_path = run_dir / "last.pt"
    if config.resume:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Cannot resume without {checkpoint_path}")
    elif run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}")

    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device is unavailable")
    if config.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS device is unavailable")
    seed_everything(config.seed)
    device = torch.device(config.device)
    train_data, val_data = load_datasets(config.data_root)
    dataset_metadata = {
        "source": "official_cifar10", "class_names": list(CLASS_NAMES),
        "archive_sha256": train_data.provenance.get("archive_sha256"),
        "split_sha256": train_data.provenance["split_file_sha256"],
        "train_size": len(train_data), "val_size": len(val_data),
    }
    model = CIFARResNet18().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate,
                                momentum=config.momentum, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    train_data = AugmentedDataset(train_data)
    train_loader = make_loader(train_data, config, 1, training=True)
    val_loader = make_loader(val_data, config, 1, training=False)
    if config.mode == "smoke" and (config.train_batches >= len(train_loader)
                                    or config.val_batches >= len(val_loader)):
        raise ValueError("Smoke batch limits must be smaller than the complete split")

    history, completed, best_accuracy, best_epoch = [], 0, -1.0, 0
    if config.resume:
        state = load_checkpoint(checkpoint_path, model, optimizer, scheduler, config, dataset_metadata)
        history = state["history"]
        completed = state["epoch"]
        best_accuracy = state["best_val_accuracy"]
        best_epoch = state["best_epoch"]
    stop = min(config.epochs, completed + (config.run_epochs or config.epochs))
    if completed >= stop:
        raise ValueError("Checkpoint has already reached the requested epoch limit")
    if not config.resume:
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")

    scope = "SMOKE_PARTIAL" if config.mode == "smoke" else "FULL_SPLIT"
    print(f"{scope} | device={device} | epochs={completed + 1}..{stop}/{config.epochs}", flush=True)
    invocation_started = time.perf_counter()
    for epoch in range(completed + 1, stop + 1):
        epoch_started = time.perf_counter()
        train_loader = make_loader(train_data, config, epoch, training=True)
        val_loader = make_loader(val_data, config, epoch, training=False)
        rate = optimizer.param_groups[0]["lr"]
        train_batches = progress_batches(train_loader, config.train_batches, epoch,
                                         config.epochs, config.log_every)
        train_metrics = train_one_epoch(model, train_batches, optimizer, device)
        validation_batches = islice(val_loader, config.val_batches) if config.mode == "smoke" else val_loader
        val_metrics = evaluate_clean(model, validation_batches, device)
        scheduler.step()
        duration = time.perf_counter() - epoch_started
        elapsed = time.perf_counter() - invocation_started
        eta = elapsed / (epoch - completed) * (stop - epoch)
        row = {
            "epoch": epoch, "scope": scope,
            "train_loss": train_metrics.loss, "train_accuracy": train_metrics.accuracy,
            "train_samples": train_metrics.num_samples,
            "val_loss": val_metrics.loss, "val_accuracy": val_metrics.accuracy,
            "val_samples": val_metrics.num_samples,
            "lr": rate, "next_lr": optimizer.param_groups[0]["lr"],
            "epoch_seconds": duration, "eta_seconds": eta,
        }
        history.append(row)
        improved = val_metrics.accuracy > best_accuracy
        if improved:
            best_accuracy, best_epoch = val_metrics.accuracy, epoch
        state = checkpoint_state(model, optimizer, scheduler, config, dataset_metadata,
                                 epoch, best_accuracy, best_epoch, history)
        save_checkpoint(checkpoint_path, state)
        if improved:
            save_checkpoint(run_dir / "best.pt", state)
        (run_dir / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"{scope} | epoch {epoch}/{config.epochs} | "
              f"train loss={train_metrics.loss:.4f} accuracy={train_metrics.accuracy:.2%} "
              f"n={train_metrics.num_samples} | "
              f"validation loss={val_metrics.loss:.4f} accuracy={val_metrics.accuracy:.2%} "
              f"n={val_metrics.num_samples} | duration={duration:.1f}s "
              f"run_ETA={eta:.1f}s", flush=True)
    return history


def main(argv=None):
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
