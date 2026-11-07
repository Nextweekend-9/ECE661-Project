"""Analyze four saved full-validation ResNet patch experiments without inference."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


PATCH_SIZES = (3, 5, 7, 16)
ARTIFACT_NAMES = ("patch.pt", "optimization.csv", "evaluation.json", "config.json")
SUMMARY_FIELDS = (
    "split", "patch_size", "patch_pixels", "pixel_coverage_fraction",
    "pixel_coverage_percent", "total_samples", "clean_correct",
    "learned_successes", "random_successes", "learned_asr", "random_asr",
    "asr_difference_pp",
)


def default_run_dirs(results_root):
    root = Path(results_root)
    return {
        size: root / f"patch-full-{size}x{size}-seed42" / "full" / f"size-{size}"
        for size in PATCH_SIZES
    }


def load_run(size, directory):
    """Load and validate one saved full-validation run; never run a model."""
    directory = Path(directory)
    for name in ARTIFACT_NAMES:
        if not (directory / name).is_file():
            raise FileNotFoundError(f"Missing {name} in {directory}")
    patch = torch.load(directory / "patch.pt", map_location="cpu", weights_only=True)
    evaluation = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    with (directory / "optimization.csv").open(newline="", encoding="utf-8") as handle:
        history = list(csv.DictReader(handle))

    settings = config["configuration"]
    expected_location = (32 - size, 32 - size)
    if (settings["mode"] != "full" or settings["patch_size"] != size
            or settings["steps"] != 500 or settings["eval_batches"] is not None
            or config["scope"] != "FULL_VALIDATION"
            or evaluation["scope"] != "FULL_VALIDATION"):
        raise ValueError(f"Run {size} is not a complete full-validation experiment")
    provenance = config["dataset_provenance"]
    if (provenance["dataset_source"] != "official_cifar10"
            or provenance["split_seed"] != 42
            or provenance["train_size"] != 45000
            or provenance["val_size"] != 5000
            or provenance["official_test_instantiated"] is not False):
        raise ValueError(f"Run {size} has incompatible official dataset provenance")
    if (patch["patch_size"] != size or tuple(patch["location"]) != expected_location
            or tuple(config["location"]) != expected_location
            or patch["checkpoint_sha256"] != config["checkpoint"]["sha256"]):
        raise ValueError(f"Run {size} patch placement or checkpoint identity mismatch")
    for name in ("learned_patch", "random_patch"):
        pixels = patch[name]
        if (not isinstance(pixels, torch.Tensor) or pixels.shape != (3, size, size)
                or not pixels.is_floating_point() or not torch.isfinite(pixels).all()
                or pixels.min() < 0 or pixels.max() > 1):
            raise ValueError(f"Run {size} has invalid {name} pixels")
    if torch.equal(patch["learned_patch"], patch["random_patch"]):
        raise ValueError(f"Run {size} learned patch equals its random control")
    if len(history) != 500:
        raise ValueError(f"Run {size} must contain 500 optimization rows")
    losses = []
    for step, record in enumerate(history, 1):
        if int(record["step"]) != step:
            raise ValueError(f"Run {size} has nonsequential optimization steps")
        values = [float(record[key]) for key in (
            "loss", "patch_grad_norm", "patch_min", "patch_mean", "patch_max", "elapsed_seconds"
        )]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Run {size} has nonfinite optimization metrics")
        if not 0 <= values[2] <= values[3] <= values[4] <= 1:
            raise ValueError(f"Run {size} has out-of-range patch history")
        losses.append(values[0])

    total = evaluation["total_samples"]
    eligible = evaluation["clean_correct"]
    learned = evaluation["learned_successes"]
    random = evaluation["random_successes"]
    if (total != 5000 or not 0 < eligible <= total
            or not 0 <= learned <= eligible or not 0 <= random <= eligible
            or not math.isclose(evaluation["clean_accuracy"], eligible / total, abs_tol=1e-12)
            or not math.isclose(evaluation["learned_asr"], learned / eligible, abs_tol=1e-12)
            or not math.isclose(evaluation["random_asr"], random / eligible, abs_tol=1e-12)):
        raise ValueError(f"Run {size} has inconsistent validation counts or ASR")
    return {"patch": patch, "evaluation": evaluation, "config": config, "losses": losses}


def summarize_runs(run_dirs):
    """Check comparability and derive summary rows from recorded counts."""
    if set(run_dirs) != set(PATCH_SIZES):
        raise ValueError("Exactly the 3, 5, 7 and 16 pixel runs are required")
    runs = {size: load_run(size, run_dirs[size]) for size in PATCH_SIZES}
    reference = runs[3]
    reference_settings = reference["config"]["configuration"]
    shared_settings = ("mode", "device", "batch_size", "steps", "learning_rate", "seed", "log_every", "eval_batches")
    for size in PATCH_SIZES:
        run = runs[size]
        settings = run["config"]["configuration"]
        if (run["config"]["checkpoint"] != reference["config"]["checkpoint"]
                or run["config"]["dataset_provenance"] != reference["config"]["dataset_provenance"]
                or any(settings[key] != reference_settings[key] for key in shared_settings)
                or run["evaluation"]["clean_correct"] != reference["evaluation"]["clean_correct"]
                or run["evaluation"]["total_samples"] != reference["evaluation"]["total_samples"]):
            raise ValueError(f"Run {size} is not comparable with the 3-pixel run")
    rows = []
    for size, run in runs.items():
        evaluation = run["evaluation"]
        eligible = evaluation["clean_correct"]
        rows.append({
            "split": "validation",
            "patch_size": size,
            "patch_pixels": size * size,
            "pixel_coverage_fraction": size * size / (32 * 32),
            "pixel_coverage_percent": size * size / (32 * 32) * 100,
            "total_samples": evaluation["total_samples"],
            "clean_correct": eligible,
            "learned_successes": evaluation["learned_successes"],
            "random_successes": evaluation["random_successes"],
            "learned_asr": evaluation["learned_successes"] / eligible,
            "random_asr": evaluation["random_successes"] / eligible,
            "asr_difference_pp": (
                evaluation["learned_successes"] - evaluation["random_successes"]
            ) / eligible * 100,
        })
    return runs, rows


def save_figure(figure, destination):
    figure.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(destination.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_asr(rows, output_dir):
    sizes = [row["patch_size"] for row in rows]
    learned = [row["learned_asr"] * 100 for row in rows]
    random = [row["random_asr"] * 100 for row in rows]
    x = np.arange(len(sizes))
    figure, axis = plt.subplots(figsize=(7, 4.5), layout="constrained")
    axis.bar(x - 0.18, learned, 0.36, label="Learned patch", color="#145da0")
    axis.bar(x + 0.18, random, 0.36, label="Initial random patch", color="#df8f31")
    axis.set_xticks(x, [f"{size}×{size}" for size in sizes])
    axis.set_yscale("log")
    axis.set_ylabel("Untargeted ASR (%) · log scale")
    axis.set_xlabel("Patch size (pixels)")
    axis.set_title("Validation ASR on clean-correct CIFAR-10 images")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    save_figure(figure, output_dir / "validation_asr_learned_vs_random")


def plot_improvement(rows, output_dir):
    sizes = [row["patch_size"] for row in rows]
    differences = [row["asr_difference_pp"] for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for axis, selected in ((axes[0], slice(None)), (axes[1], slice(0, 3))):
        axis.plot(sizes[selected], differences[selected], "o-", color="#145da0", linewidth=2)
        axis.set_xticks(sizes[selected])
        axis.set_xlabel("Patch side length (pixels)")
        axis.set_ylabel("Learned − random ASR (pp)")
        axis.grid(alpha=0.25)
    axes[0].set_title("All patch sizes")
    axes[1].set_title("Detail: 3–7 pixels")
    figure.suptitle("Validation ASR improvement over matched random patches")
    save_figure(figure, output_dir / "validation_asr_improvement")


def plot_losses(runs, output_dir):
    figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for size in PATCH_SIZES:
        axis.plot(range(1, 501), runs[size]["losses"], label=f"{size}×{size}", linewidth=1)
    axis.set_yscale("log")
    axis.set_xlabel("Optimization step")
    axis.set_ylabel("True-label cross-entropy · log scale")
    axis.set_title("Patch optimization loss on training batches (validation runs)")
    axis.grid(alpha=0.25)
    axis.legend(title="Patch size", frameon=False)
    save_figure(figure, output_dir / "optimization_loss_curves")


def plot_patches(runs, output_dir):
    figure, axes = plt.subplots(4, 2, figsize=(6, 10), layout="constrained")
    for row, size in enumerate(PATCH_SIZES):
        for column, name in enumerate(("learned_patch", "random_patch")):
            pixels = runs[size]["patch"][name].permute(1, 2, 0).numpy()
            axes[row, column].imshow(pixels, interpolation="nearest", vmin=0, vmax=1)
            axes[row, column].set_title(f"{size}×{size} · {'Learned' if column == 0 else 'Initial random'}")
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
    figure.suptitle("RGB patches from full-validation experiments")
    save_figure(figure, output_dir / "validation_patch_gallery")


def analyze(run_dirs, output_dir):
    """Read the four runs and write only to a new, separate analysis directory."""
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Analysis output directory already exists: {output_dir}")
    if any(output_dir.is_relative_to(Path(directory).resolve()) for directory in run_dirs.values()):
        raise ValueError("Analysis output must not be inside an experiment directory")
    runs, rows = summarize_runs(run_dirs)
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "validation_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    plot_asr(rows, output_dir)
    plot_improvement(rows, output_dir)
    plot_losses(runs, output_dir)
    plot_patches(runs, output_dir)
    print(f"Saved validation analysis to {output_dir}")
    print("Optimizer algorithm: not recorded in saved artifacts; numeric settings verified")
    print("Per-image prediction data: unavailable in the four saved run artifacts")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default="results/resnet")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    analyze(default_run_dirs(args.results_root), args.output_dir)


if __name__ == "__main__":
    main()
