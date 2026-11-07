"""Measure four checkpoints of ONE continuous 2,000-step patch trajectory."""

import argparse
import copy
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from attacks.targeted import freeze_classifier, optimize_targeted_patch, patch_statistics, targeted_loss
from datasets import CourseCIFAR10
from evaluation.targeted import evaluate_targeted
from models import VGG16BN
from scripts.pilot_targeted_patch import model_state_snapshot, state_fingerprint, write_csv
from training.vgg import load_checkpoint, seed_everything, synchronize


CHECKPOINT_STEPS = (200, 500, 1000, 2000)


class RecordedTrainingSubset(Dataset):
    """Record actual course row IDs without changing sampling or returned data."""

    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, indices
        self.accessed = []

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row_id = self.indices[index]
        self.accessed.append(row_id)
        return self.dataset[row_id]


def assert_model_unchanged(model, before):
    after = model_state_snapshot(model)
    changed = [name for name in before if not torch.equal(before[name], after[name])]
    if changed or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise RuntimeError(f"Classifier integrity failure: {changed}")
    if any(module.training for module in model.modules()):
        raise RuntimeError("Classifier left evaluation mode")
    return state_fingerprint(after)


def make_plots(output, history, measurements):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [row["step"] for row in measurements]
    values = [100 * row["targeted_asr"] for row in measurements]
    control = 100 * measurements[0]["random_asr"]
    fig, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    axis.plot(steps, values, "o-", color="#2563eb", label="Learned universal patch")
    axis.axhline(control, color="#ea580c", linestyle="--", label=f"Same random control ({control:.3f}%)")
    for x, y, row in zip(steps, values, measurements):
        alignment = "left" if x == steps[0] else "right" if x == steps[-1] else "center"
        axis.annotate(f'{y:.2f}% ({row["numerator"]}/{row["denominator"]})', (x, y),
                      xytext=(0, 10), textcoords="offset points", ha=alignment, fontsize=9)
    axis.set(xlabel="Optimization steps", ylabel="Targeted ASR (%)",
             title="VGG16-BN | Airplane | 7x7 at (25,25) | Adam LR=0.05")
    axis.set_xticks(steps)
    axis.set_xlim(100, 2100)
    axis.set_ylim(0, max(values) * 1.25 + 0.5)
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right")
    fig.savefig(output / "asr_vs_steps.png", dpi=180)
    fig.savefig(output / "asr_vs_steps.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    all_steps = [row["step"] for row in history]
    loss = np.asarray([row["targeted_loss"] for row in history])
    axes[0, 0].plot(all_steps, loss, alpha=0.3, lw=0.7, label="Minibatch CE")
    window = 50
    axes[0, 0].plot(all_steps[window - 1:], np.convolve(loss, np.ones(window) / window, mode="valid"),
                    label="50-step trailing mean")
    axes[0, 0].plot(steps, [row["probe_targeted_loss"] for row in measurements], "o-", label="Fixed train probe CE")
    axes[0, 0].set(title="Targeted cross-entropy", ylabel="Loss")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].plot(all_steps, [row["gradient_l2"] for row in history], lw=0.7)
    axes[0, 1].set(title="Pre-update patch gradient", ylabel="L2 norm")
    for key in ("patch_min", "patch_mean", "patch_max"):
        axes[1, 0].plot(all_steps, [row[key] for row in history], label=key)
    axes[1, 0].set(title="Post-projection pixel statistics", ylim=(-0.05, 1.05))
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].plot(all_steps, [row["boundary_fraction"] for row in history])
    axes[1, 1].set(title="Fraction of pixels at 0 or 1", ylim=(0, 1))
    for axis in axes.flat:
        axis.set_xlabel("Optimization step")
        axis.grid(alpha=0.25)
    fig.savefig(output / "optimization_diagnostics.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 5, figsize=(12, 3), constrained_layout=True)
    random_patch = torch.load(output / "patch_step_200.pt", weights_only=True, map_location="cpu")["random_patch"]
    patches = [random_patch] + [torch.load(output / f"patch_step_{step}.pt", weights_only=True,
                                         map_location="cpu")["patch"] for step in steps]
    for axis, patch, label in zip(axes, patches, ["Random initialization"] + [f"Step {step}" for step in steps]):
        axis.imshow(patch.permute(1, 2, 0).numpy(), interpolation="nearest")
        axis.set_title(label, fontsize=10)
        axis.axis("off")
    fig.savefig(output / "patch_checkpoints.png", dpi=180)
    plt.close(fig)


def run_study(args):
    began = time.perf_counter()
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a fresh output directory")
    pilot_root = Path(args.pilot_dir)
    pilot = torch.load(pilot_root / "patch.pt", weights_only=True, map_location="cpu")
    config = pilot["summary"]["config"].copy()
    assert (config["target_class"], config["patch_size"], config["top"], config["left"],
            config["learning_rate"], config["batch_size"], config["seed"]) == (0, 7, 25, 25, 0.05, 128, 42)
    config.update(steps=2000, output_dir=str(output), log_every=200)
    config["device"] = args.device
    device = torch.device(args.device)
    torch.set_num_threads(config["num_threads"])
    seed_everything(config["seed"], deterministic=True)
    checkpoint_path = Path(config["checkpoint"])
    with checkpoint_path.open("rb") as handle:
        checkpoint_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    assert checkpoint_hash == pilot["summary"]["checkpoint_sha256"]
    model = VGG16BN().to(device)
    load_checkpoint(checkpoint_path, model)
    freeze_classifier(model)
    before = model_state_snapshot(model)
    before_hash = state_fingerprint(before)
    assert before_hash == pilot["summary"]["classifier_state_sha256_before"]
    training, validation = CourseCIFAR10(config["data_root"], "train"), CourseCIFAR10(config["data_root"], "val")
    assert (len(training), len(validation)) == (45000, 5000)
    indices = np.flatnonzero(training.labels != 0).tolist()
    recorded = RecordedTrainingSubset(training, indices)
    train_loader = DataLoader(recorded, batch_size=128, shuffle=True, num_workers=0,
                              generator=torch.Generator().manual_seed(42), pin_memory=device.type == "cuda")
    probe_positions = torch.randperm(len(indices), generator=torch.Generator().manual_seed(43))[:1024].tolist()
    probe_indices = [indices[index] for index in probe_positions]
    assert probe_indices == json.loads((pilot_root / "training_probe_indices.json").read_text())
    probe_loader = DataLoader(Subset(training, probe_indices), batch_size=128, shuffle=False,
                              generator=torch.Generator().manual_seed(44), num_workers=0)
    initial = torch.rand(3, 7, 7, generator=torch.Generator().manual_seed(42))
    assert torch.equal(initial, pilot["random_patch"])
    random_patch = initial.to(device)
    patch = nn.Parameter(random_patch.clone())
    initial_loss = targeted_loss(model, probe_loader, patch, target_class=0, location=(25, 25), device=device)
    assert initial_loss == pilot["summary"]["initial_training_probe_targeted_loss"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output / "training_probe_indices.json").write_text(json.dumps(probe_indices), encoding="utf-8")
    checkpoint_timings = {}
    synchronize(device)
    optimization_start = time.perf_counter()

    def save_step(row, detached_patch, optimizer):
        step = row["step"]
        if step not in CHECKPOINT_STEPS:
            return
        synchronize(device)
        checkpoint_timings[step] = time.perf_counter() - optimization_start
        assert int(next(iter(optimizer.state.values()))["step"]) == step
        torch.save({
            "step": step, "patch": detached_patch.cpu(), "random_patch": initial.clone(),
            "optimizer_state": copy.deepcopy(optimizer.state_dict()), "config": config,
            "optimization_row": row, "source_checkpoint_sha256": checkpoint_hash,
            "classifier_state_sha256": before_hash,
            "note": "Snapshot of one continuous trajectory; sampler position is recorded separately, not a resume API",
        }, output / f"patch_step_{step}.pt")

    history = optimize_targeted_patch(
        model, train_loader, patch, target_class=0, location=(25, 25), steps=2000,
        learning_rate=0.05, device=device, log_every=config["log_every"], on_step=save_step,
    )
    synchronize(device)
    optimization_seconds = time.perf_counter() - optimization_start
    assert_model_unchanged(model, before)
    assert len(recorded.accessed) == history[-1]["samples_seen"]
    write_csv(output / "optimization.csv", history)
    np.save(output / "training_sample_sequence.npy", np.asarray(recorded.accessed, dtype=np.int64))
    assert all(row["learning_rate"] == 0.05 for row in history)
    with (pilot_root / "optimization.csv").open() as handle:
        pilot_history = list(csv.DictReader(handle))
    for actual, previous in zip(history[:200], pilot_history):
        for key, value in actual.items():
            assert float(value) == float(previous[key]), (actual["step"], key)
    step200 = torch.load(output / "patch_step_200.pt", weights_only=True, map_location="cpu")
    assert torch.equal(step200["patch"], pilot["patch"])
    print("Step 200 patch and all first-200 optimization records reproduce pilot exactly", flush=True)

    # Validation starts only after all 2,000 updates; it cannot alter trajectory.
    with (pilot_root / "validation_predictions.csv").open() as handle:
        pilot_records = list(csv.DictReader(handle))
    measurements = []
    for step in CHECKPOINT_STEPS:
        state = torch.load(output / f"patch_step_{step}.pt", weights_only=True, map_location="cpu")
        current_patch = state["patch"].to(device)
        loss = targeted_loss(model, probe_loader, current_patch, target_class=0, location=(25, 25), device=device)
        val_loader = DataLoader(validation, batch_size=128, shuffle=False, num_workers=0,
                                generator=torch.Generator().manual_seed(45))
        evaluation, records = evaluate_targeted(model, val_loader, current_patch, random_patch,
                                               target_class=0, location=(25, 25), device=device)
        assert evaluation["clean_correct"] == 4705
        assert evaluation["learned"].denominator == evaluation["random"].denominator == 4188
        assert evaluation["random"].numerator == 11
        for row, previous in zip(records, pilot_records):
            assert row["clean_prediction"] == int(previous["clean_prediction"])
            assert row["random_prediction"] == int(previous["random_prediction"])
            assert row["eligible"] == (previous["eligible"] == "True")
        if step == 200:
            assert loss == pilot["summary"]["final_training_probe_targeted_loss"]
            assert evaluation["learned"].numerator == 155
            assert all(row["patched_prediction"] == int(old["patched_prediction"])
                       for row, old in zip(records, pilot_records))
        write_csv(output / f"validation_predictions_step_{step}.csv", records)
        row = {
            "step": step, "probe_targeted_loss": loss, "minibatch_targeted_loss": history[step - 1]["targeted_loss"],
            "numerator": evaluation["learned"].numerator, "denominator": evaluation["learned"].denominator,
            "targeted_asr": evaluation["learned"].asr, "random_numerator": evaluation["random"].numerator,
            "random_asr": evaluation["random"].asr, "gradient_l2": history[step - 1]["gradient_l2"],
            "samples_seen": history[step - 1]["samples_seen"],
            "cumulative_optimization_seconds": checkpoint_timings[step], **patch_statistics(current_patch),
        }
        row["classifier_state_unchanged"] = assert_model_unchanged(model, before) == before_hash
        measurements.append(row)
        print(json.dumps(row), flush=True)
    write_csv(output / "checkpoint_metrics.csv", measurements)
    make_plots(output, history, measurements)
    with checkpoint_path.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == checkpoint_hash
    summary = {
        "config": config, "initial_probe_targeted_loss": initial_loss,
        "checkpoint_metrics": measurements, "optimization_seconds": optimization_seconds,
        "total_wall_seconds": time.perf_counter() - began,
        "actual_steps": len(history), "training_sample_exposures": len(recorded.accessed),
        "unique_training_samples": len(set(recorded.accessed)),
        "gradient_l2_min": min(row["gradient_l2"] for row in history),
        "gradient_l2_max": max(row["gradient_l2"] for row in history),
        "nonzero_gradient_steps": sum(row["gradient_l2"] > 0 for row in history),
        "all_updates_in_pixel_bounds": all(0 <= row["patch_min"] <= row["patch_max"] <= 1 for row in history),
        "first_200_steps_and_patch_match_pilot_exactly": True,
        "validation_eligibility_and_random_predictions_match_pilot_exactly": True,
        "classifier_state_sha256_before": before_hash,
        "classifier_state_sha256_after": assert_model_unchanged(model, before),
        "classifier_state_tensors_checked": len(before),
        "classifier_parameter_tensors_checked": len(list(model.parameters())),
        "source_checkpoint_sha256": checkpoint_hash, "source_checkpoint_unchanged": True,
        "single_optimizer_and_continuous_loader": True,
        "validation_performed_only_after_2000_steps": True,
        "checkpoint_steps_prespecified": list(CHECKPOINT_STEPS),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f'COMPLETE: optimization={optimization_seconds:.3f}s; total={summary["total_wall_seconds"]:.3f}s', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run_study(parser.parse_args())


if __name__ == "__main__":
    main()
