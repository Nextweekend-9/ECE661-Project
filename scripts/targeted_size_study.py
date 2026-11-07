"""Controlled Airplane-only 500-step size pilot, reusing the existing 7x7 run."""

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from attacks.targeted import (freeze_classifier, optimize_targeted_patch, patch_statistics,
                             targeted_loss, validate_attack_settings)
from datasets import CourseCIFAR10
from evaluation.targeted import evaluate_targeted
from models import VGG16BN
from scripts.pilot_targeted_patch import model_state_snapshot, state_fingerprint, write_csv
from scripts.targeted_step_study import RecordedTrainingSubset, assert_model_unchanged
from training.vgg import load_checkpoint, seed_everything, synchronize


SIZES = (3, 5, 7, 16)
DIAGNOSTIC_STEPS = (200, 300, 400, 500)


def bottom_right_location(size):
    location = (32 - size, 32 - size)
    validate_attack_settings(size, location, 0)
    return location


def verify_reusable_checkpoint(state, model_hash, checkpoint_hash):
    """Validate the SNAPSHOT step; the source trajectory's total budget was 2000."""
    config = state["config"]
    expected = {"target_class": 0, "patch_size": 7, "top": 25, "left": 25,
                "learning_rate": 0.05, "batch_size": 128, "seed": 42, "probe_size": 1024}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("7x7 checkpoint configuration differs from the size protocol")
    if state["step"] != 500 or state["patch"].shape != (3, 7, 7):
        raise ValueError("Expected a 500-step 7x7 patch snapshot")
    if state["classifier_state_sha256"] != model_hash or state["source_checkpoint_sha256"] != checkpoint_hash:
        raise ValueError("Source VGG weights differ")
    if not torch.equal(state["random_patch"], torch.rand(3, 7, 7, generator=torch.Generator().manual_seed(42))):
        raise ValueError("Random control/initialization differs")
    optimizer = state["optimizer_state"]
    if optimizer["param_groups"][0]["lr"] != 0.05 or len(optimizer["state"]) != 1:
        raise ValueError("Unexpected Adam state")
    if int(next(iter(optimizer["state"].values()))["step"]) != 500:
        raise ValueError("Adam was not continuous through step 500")
    if not torch.isfinite(state["patch"]).all() or state["patch"].min() < 0 or state["patch"].max() > 1:
        raise ValueError("Invalid saved patch pixels")


def numeric_history(path, limit=500):
    with Path(path).open() as handle:
        return [{key: float(value) for key, value in row.items()}
                for row in list(csv.DictReader(handle))[:limit]]


def plot_results(output, results, diagnostics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = [row["patch_size"] for row in results]
    fig, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for key, color, label in (("targeted_asr", "#2563eb", "Learned patch (500 steps)"),
                              ("random_asr", "#ea580c", "Size-matched random patch")):
        values = [row[key] * 100 for row in results]
        axis.plot(sizes, values, "o-", color=color, label=label)
        for size, value in zip(sizes, values):
            axis.annotate(f"{value:.2f}%", (size, value), xytext=(0, 9 if key == "targeted_asr" else -17),
                          textcoords="offset points", ha="center", color=color, fontsize=9)
    axis.set(xlabel="Square patch side (pixels)", ylabel="Targeted ASR (%)",
             title="VGG16-BN | Airplane | bottom-right | Adam LR=0.05, seed=42",
             xticks=sizes, xlim=(2, 17), ylim=(-4, 108))
    axis.grid(alpha=0.25)
    axis.legend()
    fig.savefig(output / "asr_vs_size.png", dpi=180)
    fig.savefig(output / "asr_vs_size.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(13, 6), constrained_layout=True)
    for column, size in enumerate(sizes):
        saved = torch.load(output / f"size_{size}" / "patch_step_500.pt", weights_only=True, map_location="cpu")
        for row_index, (key, label) in enumerate((("random_patch", "Random"), ("patch", "Learned"))):
            axes[row_index, column].imshow(saved[key].permute(1, 2, 0).numpy(), interpolation="nearest")
            axes[row_index, column].set_title(f"{label} {size}x{size}")
            axes[row_index, column].axis("off")
            plt.imsave(output / f"size_{size}" / f"{key}.png", saved[key].permute(1, 2, 0).numpy())
    fig.suptitle("Patch pixels (each tile enlarged separately; not equal area on images)")
    fig.savefig(output / "patch_visualizations.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(14, 7), constrained_layout=True)
    for column, size in enumerate(sizes):
        history = numeric_history(output / f"size_{size}" / "optimization.csv")
        points = [row for row in diagnostics if row["patch_size"] == size]
        step = [row["step"] for row in history]
        loss = [row["targeted_loss"] for row in history]
        axes[0, column].plot(step, loss, alpha=0.25, lw=0.6, label="Minibatch CE")
        axes[0, column].plot(step[49:], np.convolve(loss, np.ones(50) / 50, mode="valid"), label="50-step mean")
        axes[0, column].plot([p["step"] for p in points], [p["probe_targeted_loss"] for p in points], "o-", label="Fixed train probe")
        axes[0, column].set(title=f"{size}x{size} targeted CE", xlabel="Step", ylabel="Loss")
        axes[0, column].legend(fontsize=7)
        axes[1, column].plot([p["step"] for p in points], [100 * p["targeted_asr"] for p in points], "o-")
        axes[1, column].axhline(100 * points[-1]["random_asr"], color="#ea580c", linestyle="--")
        axes[1, column].set(title=f"{size}x{size} held-out ASR", xlabel="Saved step", ylabel="ASR (%)")
        for row in range(2):
            axes[row, column].grid(alpha=0.25)
    fig.savefig(output / "plateau_diagnostics.png", dpi=180)
    plt.close(fig)


def run_study(args):
    began = time.perf_counter()
    prior = Path(args.step_study_dir)
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a fresh output directory")
    previous = json.loads((prior / "summary.json").read_text())
    base_config = previous["config"]
    torch.set_num_threads(base_config["num_threads"])
    seed_everything(42, True)
    device = torch.device(args.device)
    model_checkpoint = Path(base_config["checkpoint"])
    with model_checkpoint.open("rb") as handle:
        checkpoint_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    model = VGG16BN().to(device)
    load_checkpoint(model_checkpoint, model)
    freeze_classifier(model)
    before = model_state_snapshot(model)
    model_hash = state_fingerprint(before)
    reusable = torch.load(prior / "patch_step_500.pt", weights_only=True, map_location="cpu")
    verify_reusable_checkpoint(reusable, model_hash, checkpoint_hash)
    if checkpoint_hash != previous["source_checkpoint_sha256"]:
        raise ValueError("Model checkpoint changed")
    training = CourseCIFAR10(base_config["data_root"], "train")
    validation = CourseCIFAR10(base_config["data_root"], "val")
    assert (len(training), len(validation)) == (45000, 5000)
    indices = np.flatnonzero(training.labels != 0).tolist()
    probe_indices = json.loads((prior / "training_probe_indices.json").read_text())
    expected_probe = torch.randperm(len(indices), generator=torch.Generator().manual_seed(43))[:1024].tolist()
    assert probe_indices == [indices[index] for index in expected_probe]
    reference_sequence = np.load(prior / "training_sample_sequence.npy", allow_pickle=False)[:63895]
    assert len(reference_sequence) == 63895
    with (prior / "validation_predictions_step_500.csv").open() as handle:
        reference_predictions = list(csv.DictReader(handle))
    probe_loader = DataLoader(Subset(training, probe_indices), batch_size=128, shuffle=False, num_workers=0,
                              generator=torch.Generator().manual_seed(44))
    output.mkdir(parents=True, exist_ok=True)
    (output / "training_probe_indices.json").write_text(json.dumps(probe_indices), encoding="utf-8")
    results, diagnostics = [], []
    # Re-evaluate the reuse candidate BEFORE starting any additional training.
    for size in (7, 3, 5, 16):
        location = bottom_right_location(size)
        config = {**base_config, "steps": 500, "patch_size": size, "top": location[0], "left": location[1],
                  "device": args.device, "seed": 42, "learning_rate": 0.05, "target_class": 0,
                  "output_dir": str(output / f"size_{size}"), "log_every": 100}
        case = Path(config["output_dir"])
        case.mkdir()
        (case / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        random_patch = torch.rand(3, size, size, generator=torch.Generator().manual_seed(42)).to(device)
        initial_loss = targeted_loss(model, probe_loader, random_patch, target_class=0, location=location, device=device)
        reused = size == 7
        if reused:
            assert torch.equal(random_patch.cpu(), reusable["random_patch"])
            history = numeric_history(prior / "optimization.csv")
            saved_steps = (200, 500)
            for step in saved_steps:
                shutil.copyfile(prior / f"patch_step_{step}.pt", case / f"patch_step_{step}.pt")
            write_csv(case / "optimization.csv", history)
            np.save(case / "training_sample_sequence.npy", reference_sequence)
            current_optimization_seconds = 0.0
            original_seconds = next(row["cumulative_optimization_seconds"] for row in previous["checkpoint_metrics"] if row["step"] == 500)
        else:
            seed_everything(42, True)
            recorded = RecordedTrainingSubset(training, indices)
            loader = DataLoader(recorded, batch_size=128, shuffle=True, num_workers=0,
                                generator=torch.Generator().manual_seed(42), pin_memory=device.type == "cuda")
            patch = nn.Parameter(random_patch.clone())
            saved_steps = DIAGNOSTIC_STEPS
            synchronize(device)
            optimization_start = time.perf_counter()

            def capture(row, detached_patch, optimizer):
                if row["step"] in saved_steps:
                    torch.save({"step": row["step"], "patch": detached_patch.cpu(),
                                "random_patch": random_patch.detach().cpu().clone(),
                                "optimizer_state": copy.deepcopy(optimizer.state_dict()),
                                "config": config, "optimization_row": row,
                                "source_checkpoint_sha256": checkpoint_hash,
                                "classifier_state_sha256": model_hash}, case / f'patch_step_{row["step"]}.pt')

            print(f"TRAIN size={size} location={location} steps=500", flush=True)
            history = optimize_targeted_patch(model, loader, patch, target_class=0, location=location,
                                              steps=500, learning_rate=0.05, device=device, log_every=100, on_step=capture)
            synchronize(device)
            current_optimization_seconds = time.perf_counter() - optimization_start
            original_seconds = current_optimization_seconds
            sequence = np.asarray(recorded.accessed, dtype=np.int64)
            assert np.array_equal(sequence, reference_sequence), "Training sequence differs between sizes"
            np.save(case / "training_sample_sequence.npy", sequence)
            write_csv(case / "optimization.csv", history)
            assert_model_unchanged(model, before)
        assert len(history) == 500 and int(history[-1]["samples_seen"]) == 63895
        assert all(row["learning_rate"] == 0.05 for row in history)
        case_points, random_reference = [], None
        for step in saved_steps:
            saved = torch.load(case / f"patch_step_{step}.pt", weights_only=True, map_location="cpu")
            patch = saved["patch"].to(device)
            assert int(next(iter(saved["optimizer_state"]["state"].values()))["step"]) == step
            assert torch.equal(saved["random_patch"], random_patch.cpu())
            probe_loss = targeted_loss(model, probe_loader, patch, target_class=0, location=location, device=device)
            loader = DataLoader(validation, batch_size=128, shuffle=False, num_workers=0,
                                generator=torch.Generator().manual_seed(45))
            evaluation, records = evaluate_targeted(model, loader, patch, random_patch,
                                                   target_class=0, location=location, device=device)
            assert evaluation["clean_correct"] == 4705
            assert evaluation["learned"].denominator == evaluation["random"].denominator == 4188
            for record, ref in zip(records, reference_predictions):
                assert record["clean_prediction"] == int(ref["clean_prediction"])
                assert record["eligible"] == (ref["eligible"] == "True")
            controls = [row["random_prediction"] for row in records]
            if random_reference is None:
                random_reference = controls
            assert controls == random_reference
            if reused and step == 500:
                assert evaluation["learned"].numerator == 250 and evaluation["random"].numerator == 11
                assert probe_loss == next(row["probe_targeted_loss"] for row in previous["checkpoint_metrics"] if row["step"] == 500)
                assert all(row["patched_prediction"] == int(ref["patched_prediction"])
                           and row["random_prediction"] == int(ref["random_prediction"])
                           for row, ref in zip(records, reference_predictions))
                print("REUSE VERIFIED: 7x7 step 500 reproduces 250/4188; all predictions match", flush=True)
            write_csv(case / f"validation_predictions_step_{step}.csv", records)
            row = {"patch_size": size, "step": step, "probe_targeted_loss": probe_loss,
                   "minibatch_targeted_loss": history[step - 1]["targeted_loss"],
                   "numerator": evaluation["learned"].numerator, "denominator": evaluation["learned"].denominator,
                   "targeted_asr": evaluation["learned"].asr, "random_numerator": evaluation["random"].numerator,
                   "random_asr": evaluation["random"].asr, "gradient_l2": history[step - 1]["gradient_l2"],
                   **patch_statistics(patch)}
            case_points.append(row)
            diagnostics.append(row)
            assert_model_unchanged(model, before)
        final = case_points[-1]
        windows = {f"{start}-{end}": float(np.mean([row["targeted_loss"] for row in history[start-1:end]]))
                   for start, end in ((301, 350), (351, 400), (401, 450), (451, 500))}
        result = {**final, "top": location[0], "left": location[1], "initial_probe_targeted_loss": initial_loss,
                  "optimization_seconds_original": original_seconds,
                  "optimization_seconds_new": current_optimization_seconds, "reused_7x7_checkpoint": reused,
                  "gradient_l2_min": min(row["gradient_l2"] for row in history),
                  "gradient_l2_max": max(row["gradient_l2"] for row in history),
                  "all_gradient_steps_finite_nonzero": all(np.isfinite(row["gradient_l2"]) and row["gradient_l2"] > 0 for row in history),
                  "all_steps_in_pixel_bounds": all(0 <= row["patch_min"] <= row["patch_max"] <= 1 for row in history),
                  "late_minibatch_loss_means": windows, "samples_seen": 63895,
                  "classifier_state_unchanged": assert_model_unchanged(model, before) == model_hash,
                  "training_sequence_matches_previous_7x7": True}
        results.append(result)
        (case / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)
    results.sort(key=lambda row: row["patch_size"])
    write_csv(output / "size_metrics.csv", [{k: v for k, v in row.items() if k != "late_minibatch_loss_means"} for row in results])
    write_csv(output / "plateau_metrics.csv", sorted(diagnostics, key=lambda row: (row["patch_size"], row["step"])))
    plot_results(output, results, diagnostics)
    with model_checkpoint.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == checkpoint_hash
    summary = {"results": results, "plateau_measurements": diagnostics,
               "historical_7x7_step_study": previous["checkpoint_metrics"],
               "target_class": 0, "steps_per_size": 500, "learning_rate": 0.05, "seed": 42,
               "training_pool_non_target": len(indices), "validation_denominator": 4188,
               "model_checkpoint_sha256": checkpoint_hash,
               "classifier_state_sha256_before": model_hash,
               "classifier_state_sha256_after": assert_model_unchanged(model, before),
               "classifier_parameter_tensors_checked": len(list(model.parameters())),
               "classifier_full_state_tensors_checked": len(before),
               "newly_optimized_sizes": [3, 5, 16], "reused_sizes": [7],
               "new_optimization_seconds_total": sum(row["optimization_seconds_new"] for row in results),
               "total_wall_seconds": time.perf_counter() - began}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f'COMPLETE size study: {summary["total_wall_seconds"]:.3f}s; no other targets trained', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step-study-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run_study(parser.parse_args())


if __name__ == "__main__":
    main()
