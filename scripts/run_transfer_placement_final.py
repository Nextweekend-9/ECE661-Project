"""Run every transfer and placement final evaluation, validation first.

For each split in --splits (default: val, then test) this runs

  - untargeted transfer: ResNet seeds 42/43/44 -> DenseNet and VGG
  - targeted transfer:   ResNet seeds 42/43/44 -> DenseNet and VGG (40 patches each)
  - placement:           the three committed DenseNet seed runs, re-evaluated

and writes one JSON (plus a predictions .npz) per run under --out. No patch
is trained or tuned here. A run whose output already exists is skipped, so
the command can be re-issued after a Colab disconnect and will resume.

The validation pass comes first on purpose: scripts/summarize_final_results.py
checks that every seed-42 validation count equals the committed result files
before the test numbers are treated as final.

    python -m scripts.run_transfer_placement_final \\
        --data-root /content/drive/MyDrive/ece661/data/cifar10-official \\
        --densenet-checkpoint /content/drive/MyDrive/ece661/checkpoints/densenet/best.pt \\
        --vgg-checkpoint /content/drive/MyDrive/ece661/checkpoints/vgg/best.pt
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SEEDS = (42, 43, 44)
UNTARGETED_DIRS = {42: "artifacts/resnet-untargeted",
                   43: "artifacts/resnet-untargeted-seed43",
                   44: "artifacts/resnet-untargeted-seed44"}
TARGETED_DIRS = {42: "artifacts/resnet-targeted",
                 43: "artifacts/resnet-targeted-seed43",
                 44: "artifacts/resnet-targeted-seed44"}
PLACEMENT_RUNS = {42: "artifacts/placement/densenet-placement.json",
                  43: "artifacts/placement/densenet-placement-seed43.json",
                  44: "artifacts/placement/densenet-placement-seed44.json"}


def plan(args):
    """Every (description, output path, command) to run, in order."""
    checkpoints = {"densenet": args.densenet_checkpoint, "vgg": args.vgg_checkpoint}
    out = Path(args.out)
    jobs = []
    for split in args.splits:
        common = ["--data-root", args.data_root, "--split", split]
        for seed in SEEDS:
            for model, checkpoint in checkpoints.items():
                target = out / "transfer" / "untargeted" / f"{model}-from-resnet-seed{seed}-{split}.json"
                jobs.append((f"untargeted {model} seed {seed} {split}", target, [
                    "-m", "scripts.transfer_eval", "--model", model,
                    "--checkpoint", checkpoint, "--artifact-dir", UNTARGETED_DIRS[seed],
                    *common, "--output", str(target)]))
                target = out / "transfer" / "targeted" / f"{model}-targeted-from-resnet-seed{seed}-{split}.json"
                jobs.append((f"targeted {model} seed {seed} {split}", target, [
                    "-m", "scripts.targeted_transfer_eval", "--model", model,
                    "--checkpoint", checkpoint, "--artifact-dir", TARGETED_DIRS[seed],
                    *common, "--output", str(target)]))
        for seed in SEEDS:
            target = out / "placement" / f"densenet-placement-seed{seed}-{split}.json"
            jobs.append((f"placement densenet seed {seed} {split}", target, [
                "-m", "scripts.placement_final_eval", "--model", "densenet",
                "--checkpoint", args.densenet_checkpoint, "--run", PLACEMENT_RUNS[seed],
                "--data-root", args.data_root, "--split", split, "--output", str(target)]))
    return jobs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--densenet-checkpoint", required=True)
    parser.add_argument("--vgg-checkpoint", required=True)
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    parser.add_argument("--out", default="final_results")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    jobs = plan(args)
    failed = []
    started = time.time()
    for index, (label, target, command) in enumerate(jobs, 1):
        if target.exists():
            print(f"[{index}/{len(jobs)}] skip (exists): {label}")
            continue
        print(f"[{index}/{len(jobs)}] running: {label}", flush=True)
        log = target.with_suffix(".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as handle:
            code = subprocess.run([sys.executable, *command], stdout=handle,
                                  stderr=subprocess.STDOUT).returncode
        if code != 0:
            failed.append(label)
            target.unlink(missing_ok=True)
            print(f"    FAILED (exit {code}); see {log}")
            print("    " + "".join(log.read_text().splitlines(keepends=True)[-5:]).replace("\n", "\n    "))
        else:
            log.unlink()
        print(f"    elapsed {(time.time() - started) / 60:.1f} min", flush=True)
    if failed:
        print(f"\n{len(failed)} run(s) failed: {failed}")
        return 1
    print(f"\nAll {len(jobs)} runs present under {args.out}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
