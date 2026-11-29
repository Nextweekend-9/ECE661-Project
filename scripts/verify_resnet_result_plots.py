"""Reconstruct five original ResNet final-test plots without writing figures."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SIZES = (3, 5, 7, 16)
SEEDS = (42, 43, 44)
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog",
           "frog", "horse", "ship", "truck")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def key(row: dict, targeted: bool) -> tuple[int, int, int | None]:
    return (int(row["seed"]), int(row["patch_size"]),
            int(row["target_class"]) if targeted else None)


def checked_inputs(root: Path, attack: str, consolidated: dict) -> tuple[list[dict], list[dict]]:
    targeted = attack == "targeted"
    base = root / "final_results" / "resnet" / attack
    manifest = json.loads((base / "evaluation_manifest.json").read_text(encoding="utf-8"))
    csv_path = base / "results.csv"
    expected_hash = consolidated["input_csv_sha256"][csv_path.relative_to(root).as_posix()]
    require(digest(csv_path) == expected_hash, f"{attack}: source CSV hash mismatch")
    require(manifest["scope"] == "FINAL_TEST", f"{attack}: wrong manifest scope")

    reports = {}
    for split in ("test", "validation"):
        source = root / manifest[f"source_{split}_report"]
        require(digest(source) == manifest[f"source_{split}_report_sha256"],
                f"{attack}: {split} report hash mismatch")
        reports[split] = json.loads(source.read_text(encoding="utf-8"))
        require(reports[split]["checkpoint_sha256"] == manifest["classifier_sha256"],
                f"{attack}: {split} checkpoint mismatch")
    require(reports["test"]["scope"] == "FINAL_TEST"
            and reports["test"]["official_test_evaluated"] is True
            and reports["test"]["split_images"] == 10000,
            f"{attack}: invalid test report")
    require(reports["validation"]["scope"] == "FULL_VALIDATION_RECHECK"
            and reports["validation"]["official_test_evaluated"] is False
            and reports["validation"]["split_images"] == 5000,
            f"{attack}: invalid validation report")

    expected = {(seed, size, target)
                for seed in SEEDS for size in SIZES
                for target in (range(10) if targeted else (None,))}
    results = read_csv(csv_path)
    comparisons = read_csv(base / "validation_comparison.csv")
    require(len(results) == len(comparisons) == len(expected),
            f"{attack}: incomplete CSV rows")
    by_test = {key(row, targeted): row for row in reports["test"]["results"]}
    by_val = {key(row, targeted): row for row in reports["validation"]["results"]}
    require(set(by_test) == set(by_val) == expected, f"{attack}: report keys differ")
    require({key(row, targeted) for row in results} == expected
            and {key(row, targeted) for row in comparisons} == expected,
            f"{attack}: CSV keys differ")

    for row in results:
        identity = key(row, targeted)
        report = by_test[identity]
        eligible = int(row["eligible"])
        require(eligible > 0 and eligible == report["asr_denominator"],
                f"{attack}: eligible count differs at {identity}")
        require(row["patch_sha256"] == report["patch_sha256"],
                f"{attack}: patch identity differs at {identity}")
        for kind in ("learned", "random"):
            count = int(row[f"{kind}_successes"])
            require(0 <= count <= eligible and count == report[f"{kind}_successes"],
                    f"{attack}: {kind} count differs at {identity}")
            require(abs(float(row[f"{kind}_asr_pct"]) - 100 * count / eligible) < 1e-10,
                    f"{attack}: {kind} ASR differs at {identity}")

    test_by_key = {key(row, targeted): row for row in results}
    for comparison in comparisons:
        identity = key(comparison, targeted)
        test = test_by_key[identity]
        val = by_val[identity]
        require(test["patch_sha256"] == val["patch_sha256"],
                f"{attack}: validation patch identity differs at {identity}")
        expected_val = 100 * val["learned_successes"] / val["asr_denominator"]
        require(abs(float(comparison["validation_learned_asr_pct"]) - expected_val) < 1e-10,
                f"{attack}: validation ASR differs at {identity}")
        require(abs(float(comparison["test_learned_asr_pct"])
                    - float(test["learned_asr_pct"])) < 1e-10,
                f"{attack}: test comparison differs at {identity}")
    return results, comparisons


def check_pixels(fig, path: Path, audit_hashes: dict[str, str], root: Path) -> dict:
    relative = path.relative_to(root).as_posix()
    require(digest(path) == audit_hashes[relative], f"{relative}: original PNG hash changed")
    buffer = io.BytesIO()
    fig.savefig(buffer, dpi=300)
    plt.close(fig)
    buffer.seek(0)
    with Image.open(buffer) as rendered, Image.open(path) as original:
        actual = np.asarray(rendered.convert("RGBA"))
        expected = np.asarray(original.convert("RGBA"))
    require(actual.shape == expected.shape and np.array_equal(actual, expected),
            f"{relative}: raster pixels differ")
    return {"figure": relative, "status": "PASS", "source_png_sha256": digest(path),
            "raster_shape": list(expected.shape), "different_pixels": 0}


def line_figure(rows: list[dict], attack: str):
    means = {}
    for kind in ("learned", "random"):
        means[kind] = [np.mean([100 * int(row[f"{kind}_successes"])
                                / int(row["eligible"])
                                for row in rows if int(row["patch_size"]) == size])
                       for size in SIZES]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(SIZES, means["learned"], marker="o", label="Learned patch")
    ax.plot(SIZES, means["random"], marker="s", label="Matched random patch")
    ax.set_xticks(SIZES)
    ax.set_xlabel("Patch side (pixels)")
    ax.set_ylabel(f"{attack.capitalize()} test ASR (%)")
    ax.set_title("Mean across seeds" if attack == "untargeted"
                 else "Equal-weight mean across targets and seeds")
    ax.grid(True, alpha=0.25)
    ax.legend()
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    return fig


def heatmap_figure(rows: list[dict]):
    matrix = np.array([
        [np.mean([100 * int(row["learned_successes"]) / int(row["eligible"])
                  for row in rows if int(row["patch_size"]) == size
                  and int(row["target_class"]) == target])
         for target in range(10)] for size in SIZES])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    image = ax.imshow(matrix, vmin=0, vmax=100, cmap="viridis", aspect="auto")
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(4), [f"{size}x{size}" for size in SIZES])
    ax.set_title("Mean targeted test ASR across three seeds (%)")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    return fig


def validation_figure(comparisons: list[dict], attack: str):
    validation = [float(row["validation_learned_asr_pct"]) for row in comparisons]
    test = [float(row["test_learned_asr_pct"]) for row in comparisons]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(validation, test, alpha=0.6)
    ax.plot([0, 100], [0, 100], "k--", linewidth=1)
    ax.set(xlabel="Validation ASR (%)", ylabel="Official test ASR (%)",
           xlim=(0, 100), ylim=(0, 100),
           title=f"ResNet {attack}: matched patches")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    return fig


def verify(root: Path) -> dict:
    require(matplotlib.__version__ == "3.11.2",
            "Pixel comparison requires the original Matplotlib version 3.11.2")
    consolidated = json.loads((root / "final_results/consolidated/summary.json")
                              .read_text(encoding="utf-8"))
    audit = json.loads((root / "final_results/audit/audit_results.json")
                       .read_text(encoding="utf-8"))
    findings = []
    counts = {}
    for attack in ("untargeted", "targeted"):
        rows, comparisons = checked_inputs(root, attack, consolidated)
        base = root / "final_results/resnet" / attack
        counts[attack] = {"test_configurations": len(rows),
                          "validation_test_pairs": len(comparisons)}
        plots = [("learned_vs_random_asr.png", line_figure(rows, attack))]
        if attack == "targeted":
            plots.append(("targeted_asr_heatmap.png", heatmap_figure(rows)))
        plots.append(("validation_vs_test.png", validation_figure(comparisons, attack)))
        for name, fig in plots:
            findings.append(check_pixels(fig, base / name,
                                         audit["protected_file_sha256"], root))
    return {"scope": "Five original ResNet final-test result plots; no model inference",
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
            "method": "Recompute rates from integer counts; match test and validation reports and patch identities; redraw in memory with Matplotlib 3.11.2; compare every RGBA pixel to the hash-verified original PNG.",
            "matplotlib_version": matplotlib.__version__,
            "configurations": counts, "figures": findings,
            "limitations": "This verifies saved counts and original plot rasters. It does not rerun the classifier or independently reproduce the full final-test evaluation."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path,
                        help="Write a new evidence JSON file; never overwrite an existing file")
    args = parser.parse_args()
    result = verify(args.root.resolve())
    payload = json.dumps(result, indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
