"""One fixed-location universal targeted patch; no validation-based tuning."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from attacks.patch import apply_patch
from attacks.targeted import (fixed_locations, freeze_classifier, optimize_targeted_patch,
                             patch_statistics, targeted_loss, validate_attack_settings)
from datasets import CourseCIFAR10
from evaluation.targeted import evaluate_targeted
from models import VGG16BN
from training.vgg import load_checkpoint, seed_everything, synchronize


CLASS_NAMES = ("Airplane", "Automobile", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck")


def model_state_snapshot(model):
    """Include normalization and BatchNorm buffers, not just trainable weights."""
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def state_fingerprint(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.contiguous().numpy().tobytes())
    return digest.hexdigest()


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def save_visualizations(output, patch, initial, history, records, validation, location, target_class):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    patch, initial = patch.detach().cpu(), initial.detach().cpu()
    fig, axes = plt.subplots(1, 2, figsize=(6, 3), constrained_layout=True)
    for axis, image, title in zip(axes, (initial, patch), ("Random control / initialization", "Optimized universal patch")):
        axis.imshow(image.permute(1, 2, 0).numpy(), interpolation="nearest")
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    fig.suptitle(f"Target: {CLASS_NAMES[target_class]} | {tuple(patch.shape)} | location {location}")
    fig.savefig(output / "patch_comparison.png", dpi=180)
    plt.close(fig)
    plt.imsave(output / "patch.png", patch.permute(1, 2, 0).numpy())
    plt.imsave(output / "random_patch.png", initial.permute(1, 2, 0).numpy())

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), constrained_layout=True)
    steps = [row["step"] for row in history]
    axes[0].plot(steps, [row["targeted_loss"] for row in history])
    axes[0].set(title="Training minibatch targeted CE", ylabel="Loss")
    axes[1].plot(steps, [row["gradient_l2"] for row in history])
    axes[1].set(title="Pre-update patch gradient", ylabel="L2 norm")
    for key in ("patch_min", "patch_mean", "patch_max"):
        axes[2].plot(steps, [row[key] for row in history], label=key)
    axes[2].set(title="Post-projection patch pixels", ylim=(-0.05, 1.05))
    axes[2].legend(fontsize=8)
    for axis in axes:
        axis.set_xlabel("Adam step")
        axis.grid(alpha=0.25)
    fig.savefig(output / "optimization.png", dpi=180)
    plt.close(fig)

    # Explicit outcome-based examples, never used to estimate overall ASR.
    examples = []
    for success in (True, False):
        examples.extend([row for row in records if row["eligible"] and row["targeted_success"] == success][:2])
    if not examples:
        return []
    fig, axes = plt.subplots(len(examples), 3, figsize=(9, 2.7 * len(examples)),
                             squeeze=False, constrained_layout=True)
    for row_index, record in enumerate(examples):
        image, _ = validation[record["sample_index"]]
        inputs = (image, apply_patch(image[None], patch, locations=fixed_locations(1, location))[0],
                  apply_patch(image[None], initial, locations=fixed_locations(1, location))[0])
        for column, (pixels, name, prefix) in enumerate(zip(inputs, ("Clean", "Optimized", "Random"),
                                                          ("clean", "patched", "random"))):
            axis = axes[row_index, column]
            axis.imshow(pixels.permute(1, 2, 0).numpy(), interpolation="nearest")
            predicted = CLASS_NAMES[record[f"{prefix}_prediction"]]
            axis.set_title(f'{name}: {predicted}\nP(target)={record[f"{prefix}_target_probability"]:.3f}', fontsize=10)
            axis.set_xticks([])
            axis.set_yticks([])
            if column == 0:
                outcome = "success" if record["targeted_success"] else "failure"
                axis.set_ylabel(f'val #{record["sample_index"]}\ntrue: {CLASS_NAMES[record["true_label"]]}\n{outcome}', fontsize=9)
    fig.suptitle("Illustrative eligible validation examples: first 2 successes and first 2 failures")
    fig.savefig(output / "prediction_examples.png", dpi=180)
    plt.close(fig)
    return [record["sample_index"] for record in examples]


def run_pilot(args):
    began = time.perf_counter()
    location = (args.top, args.left)
    validate_attack_settings(args.patch_size, location, args.target_class)
    if args.steps < 1 or args.batch_size < 1 or args.probe_size < 1 or args.num_threads < 1:
        raise ValueError("steps, batch_size, probe_size and num_threads must be positive")
    output = Path(args.output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory is nonempty; choose a fresh pilot directory")
    torch.set_num_threads(args.num_threads)
    seed_everything(args.seed, deterministic=True)
    device = torch.device(args.device)
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    with checkpoint_path.open("rb") as handle:
        checkpoint_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    model = VGG16BN().to(device)
    checkpoint = load_checkpoint(checkpoint_path, model)
    freeze_classifier(model)
    before = model_state_snapshot(model)
    before_fingerprint = state_fingerprint(before)

    training, validation = CourseCIFAR10(args.data_root, "train"), CourseCIFAR10(args.data_root, "val")
    if (len(training), len(validation)) != (45000, 5000):
        raise ValueError("Expected the original 45,000 train / 5,000 validation split")
    non_target_indices = np.flatnonzero(training.labels != args.target_class).tolist()
    train_subset = Subset(training, non_target_indices)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True,
                              generator=generator, num_workers=0, pin_memory=device.type == "cuda")
    probe_generator = torch.Generator().manual_seed(args.seed + 1)
    positions = torch.randperm(len(non_target_indices), generator=probe_generator)[:args.probe_size].tolist()
    probe_indices = [non_target_indices[index] for index in positions]
    probe_loader = DataLoader(Subset(training, probe_indices), batch_size=args.batch_size, shuffle=False,
                              generator=torch.Generator().manual_seed(args.seed + 2), num_workers=0)
    patch_generator = torch.Generator().manual_seed(args.seed)
    initial = torch.rand(3, args.patch_size, args.patch_size, generator=patch_generator).to(device)
    random_control = initial.detach().clone()
    patch = nn.Parameter(initial.clone())
    initial_loss = targeted_loss(model, probe_loader, patch, target_class=args.target_class,
                                 location=location, device=device)
    synchronize(device)
    optimized_at = time.perf_counter()
    history = optimize_targeted_patch(
        model, train_loader, patch, target_class=args.target_class, location=location,
        steps=args.steps, learning_rate=args.learning_rate, device=device, log_every=args.log_every,
    )
    synchronize(device)
    optimization_seconds = time.perf_counter() - optimized_at
    final_loss = targeted_loss(model, probe_loader, patch, target_class=args.target_class,
                               location=location, device=device)
    assert torch.equal(random_control, initial), "Random control was unexpectedly modified"
    val_loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False, num_workers=0,
                            generator=torch.Generator().manual_seed(args.seed + 3))
    evaluation, records = evaluate_targeted(model, val_loader, patch, random_control,
                                           target_class=args.target_class, location=location, device=device)
    if evaluation["clean_accuracy"] != checkpoint["best_val_accuracy"]:
        raise RuntimeError("Clean validation accuracy does not reproduce the source checkpoint")
    after = model_state_snapshot(model)
    changed = [name for name in before if not torch.equal(before[name], after[name])]
    if changed:
        raise RuntimeError(f"Classifier state changed: {changed}")
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError("Classifier unexpectedly accumulated gradients")
    with checkpoint_path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != checkpoint_sha256:
            raise RuntimeError("Source checkpoint file was modified")
    for kind in ("learned", "random"):
        value = evaluation[kind]
        evaluation[kind] = {**asdict(value), "asr": value.asr}
    summary = {
        "config": vars(args), "target_class_name": CLASS_NAMES[args.target_class],
        "checkpoint_epoch": checkpoint["epoch"], "checkpoint_sha256": checkpoint_sha256,
        "training_pool_non_target": len(train_subset), "train_split_samples": len(training),
        "actual_steps": len(history), "training_sample_exposures": history[-1]["samples_seen"],
        "unique_training_samples_used": min(len(train_subset), history[-1]["samples_seen"]),
        "fixed_training_probe_samples": len(probe_indices),
        "initial_training_probe_targeted_loss": initial_loss, "final_training_probe_targeted_loss": final_loss,
        "first_minibatch_loss": history[0]["targeted_loss"], "last_minibatch_loss": history[-1]["targeted_loss"],
        "optimization_seconds": optimization_seconds, "evaluation": evaluation,
        "random_control": "unchanged initial Uniform[0,1] patch; identical size and location",
        "patch_statistics": patch_statistics(patch),
        "gradient_l2_min": min(row["gradient_l2"] for row in history),
        "gradient_l2_max": max(row["gradient_l2"] for row in history),
        "nonzero_gradient_steps": sum(row["gradient_l2"] > 0 for row in history),
        "classifier_state_unchanged": not changed, "classifier_state_tensors_checked": len(before),
        "classifier_parameters_checked": len(list(model.parameters())),
        "classifier_parameter_gradients_absent": all(p.grad is None for p in model.parameters()),
        "classifier_state_sha256_before": before_fingerprint,
        "classifier_state_sha256_after": state_fingerprint(after),
        "source_checkpoint_unchanged": True,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "optimization.csv", history)
    write_csv(output / "validation_predictions.csv", records)
    (output / "training_probe_indices.json").write_text(json.dumps(probe_indices), encoding="utf-8")
    summary["illustrative_validation_indices"] = save_visualizations(
        output, patch, random_control, history, records, validation, location, args.target_class,
    )
    np.save(output / "patch.npy", patch.detach().cpu().numpy(), allow_pickle=False)
    summary["total_wall_seconds"] = time.perf_counter() - began
    torch.save({"patch": patch.detach().cpu(), "random_patch": random_control.cpu(),
                "summary": summary}, output / "patch.pt")
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    parser.add_argument("--target-class", type=int, default=0)
    parser.add_argument("--patch-size", type=int, default=7)
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--left", type=int, default=25)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--probe-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=25)
    run_pilot(parser.parse_args())


if __name__ == "__main__":
    main()
