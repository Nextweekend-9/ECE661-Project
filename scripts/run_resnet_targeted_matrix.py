"""Run the 40 ResNet targeted patch experiments sequentially and safely.

Run from the ECE661-Project repository root with the ece661-project Python.
The default action is a plan-only dry run; --execute is required to train.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

SIZES = (7, 16, 3, 5)  # First 20 configurations serve targeted transferability.
TARGETS = range(10)
STEPS = 500
BATCH = 128
LR = 0.05
SEED = 42


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_existing(folder, size, target, checkpoint_hash, data_root, checkpoint, seed=SEED):
    """Strictly validate finished results; reject partial/mismatched output."""
    names = ("patch.pt", "optimization.csv", "evaluation.json", "config.json", "manifest.json")
    for name in names:
        if not (folder / name).is_file():
            raise RuntimeError(f"Incomplete existing run {folder}: missing {name}")
    with (folder / "config.json").open(encoding="utf-8") as f:
        doc = json.load(f)
    cfg = doc["configuration"]
    required = {
        "mode": "full", "target_class": target, "patch_size": size,
        "steps": STEPS, "batch_size": BATCH, "learning_rate": LR,
        "seed": seed, "device": "cuda", "eval_batches": None,
    }
    for k, expected in required.items():
        if cfg.get(k) != expected:
            raise RuntimeError(f"Existing run {folder}: config {k} mismatch")
    for k, expected in (("data_root", data_root), ("checkpoint", checkpoint)):
        if Path(cfg[k]).resolve() != Path(expected).resolve():
            raise RuntimeError(f"Existing run {folder}: config {k} mismatch")
    if doc.get("scope") != "FULL_VALIDATION" or doc.get("optimizer") != "Adam":
        raise RuntimeError(f"Existing run {folder}: incorrect scope/optimizer")
    if doc.get("checkpoint", {}).get("sha256") != checkpoint_hash:
        raise RuntimeError(f"Existing run {folder}: checkpoint SHA mismatch")
    if tuple(doc.get("location", [])) != (32 - size, 32 - size):
        raise RuntimeError(f"Existing run {folder}: location mismatch")
    with (folder / "evaluation.json").open(encoding="utf-8") as f:
        ev = json.load(f)
    if (ev.get("scope") != "FULL_VALIDATION" or ev.get("target_class") != target
            or ev.get("total_samples") != 5000):
        raise RuntimeError(f"Existing run {folder}: incomplete or mismatched evaluation")
    eligible = ev.get("eligible_count")
    if not isinstance(eligible, int) or not 0 < eligible <= 5000:
        raise RuntimeError(f"Existing run {folder}: invalid ASR denominator")
    for k in ("learned_successes", "random_successes"):
        if not isinstance(ev.get(k), int) or not 0 <= ev[k] <= eligible:
            raise RuntimeError(f"Existing run {folder}: invalid {k}")
    for count_key, rate_key in (("learned_successes", "learned_asr"), ("random_successes", "random_asr")):
        if ev.get(rate_key) is None or abs(float(ev[rate_key]) - ev[count_key] / eligible) > 1e-8:
            raise RuntimeError(f"Existing run {folder}: inconsistent {rate_key}")
    with (folder / "optimization.csv").open(newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        steps = [int(r["step"]) for r in rows]
    if steps != list(range(1, STEPS + 1)):
        raise RuntimeError(f"Existing run {folder}: optimization history not 500 complete steps")
    with (folder / "manifest.json").open(encoding="utf-8") as f:
        manifest = json.load(f)
    patches = manifest.get("patches", [])
    if (manifest.get("evaluation_scope") != "FULL_VALIDATION" or len(patches) != 1
            or patches[0].get("file") != "patch.pt" or patches[0].get("size") != size
            or patches[0].get("target_class") != target
            or patches[0].get("sha256") != sha256(folder / "patch.pt")
            or manifest.get("victim", {}).get("best_checkpoint_sha256") != checkpoint_hash):
        raise RuntimeError(f"Existing run {folder}: invalid manifest or patch SHA")
    patch = torch.load(folder / "patch.pt", map_location="cpu", weights_only=True)
    if (patch.get("patch_size") != size or patch.get("target_class") != target
            or tuple(patch.get("location", ())) != (32 - size, 32 - size)
            or patch.get("checkpoint_sha256") != checkpoint_hash):
        raise RuntimeError(f"Existing run {folder}: patch metadata mismatch")
    for key in ("learned_patch", "random_patch"):
        t = patch.get(key)
        if (not isinstance(t, torch.Tensor) or t.shape != (3, size, size)
                or t.dtype != torch.float32 or not torch.isfinite(t).all().item()
                or t.min().item() < 0 or t.max().item() > 1):
            raise RuntimeError(f"Existing run {folder}: invalid {key}")
    return ev


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true", help="Actually run GPU training (default: plan only)")
    p.add_argument("--data-root", default="data/cifar10-official")
    p.add_argument("--checkpoint", default="results/resnet/full-20261106-seed42-100ep/full/best.pt")
    p.add_argument("--output-dir", default="results/resnet/targeted-matrix-seed42")
    args = p.parse_args()
    repo = Path.cwd().resolve()
    if not (repo / "scripts/run_resnet_targeted_patch.py").is_file():
        p.error("Run from the ECE661-Project repository root")
    data = str(Path(args.data_root).resolve())
    ckpt = str(Path(args.checkpoint).resolve())
    out = Path(args.output_dir).resolve()
    runs = [(size, target) for size in SIZES for target in TARGETS]
    print(f"Python: {sys.executable}", flush=True)
    print(f"40 sequential full runs; output root: {out}", flush=True)
    print("Order: sizes 7, 16, 3, 5; targets 0..9 each", flush=True)
    print(f"Config: 500 steps, batch 128, Adam LR {LR}, seed {SEED}, CUDA", flush=True)
    if not args.execute:
        for i, (size, target) in enumerate(runs, 1):
            folder = out / "full" / f"target-{target}-size-{size}"
            print(f"{i:02d}/40 target={target} size={size} {'EXISTS: VERIFY BEFORE RUN' if folder.exists() else 'NEW'}")
        print("PLAN ONLY. Add --execute to launch the 40-run job.")
        return
    if not Path(ckpt).is_file() or not Path(data).is_dir():
        p.error("Missing victim checkpoint or dataset directory")
    if not torch.cuda.is_available():
        p.error("CUDA unavailable: refusing full GPU experiment")
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    ckpt_hash = sha256(Path(ckpt))
    print(f"Victim SHA-256: {ckpt_hash}", flush=True)
    # Preflight every existing result before starting any new run.
    complete = {}
    for size, target in runs:
        folder = out / "full" / f"target-{target}-size-{size}"
        if folder.exists():
            complete[(size, target)] = validate_existing(folder, size, target, ckpt_hash, data, ckpt)
    print(f"Preflight: {len(complete)}/40 verified complete; {40-len(complete)} to run", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    logs = out / "_logs"
    logs.mkdir(exist_ok=True)
    start = time.perf_counter()
    durations = []
    for i, (size, target) in enumerate(runs, 1):
        folder = out / "full" / f"target-{target}-size-{size}"
        if (size, target) in complete:
            print(f"[{i}/40] SKIP verified target={target} size={size}", flush=True)
            continue
        cmd = [sys.executable, "-B", "-m", "scripts.run_resnet_targeted_patch",
               "--mode", "full", "--target-class", str(target), "--patch-size", str(size),
               "--steps", str(STEPS), "--batch-size", str(BATCH),
               "--learning-rate", str(LR), "--seed", str(SEED),
               "--device", "cuda", "--log-every", "25",
               "--data-root", data, "--checkpoint", ckpt,
               "--output-dir", str(out)]
        log = logs / f"target-{target}-size-{size}.log"
        if folder.exists() or log.exists():
            raise RuntimeError(f"Incomplete run or previous log exists: {folder} / {log}. Inspect manually.")
        print(f"\n[{i}/40] START target={target} size={size} | log={log}", flush=True)
        group_start = time.perf_counter()
        with log.open("x", encoding="utf-8") as handle:
            handle.write("COMMAND: " + subprocess.list2cmdline(cmd) + "\n")
            handle.flush()
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            proc = subprocess.Popen(cmd, cwd=repo, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace", bufsize=1)
            try:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    handle.write(line)
                    handle.flush()
                result = proc.wait()
            except KeyboardInterrupt:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise
        if result != 0:
            raise RuntimeError(f"Group {i}/40 failed (exit {result}). See {log}; stopped without retrying.")
        complete[(size, target)] = validate_existing(folder, size, target, ckpt_hash, data, ckpt)
        duration = time.perf_counter() - group_start
        durations.append(duration)
        remaining = len(runs) - len(complete)
        eta = (sum(durations) / len(durations) * remaining) if durations else 0
        ev = complete[(size, target)]
        print(f"[{i}/40] VERIFIED: {len(complete)}/40 complete; {duration:.1f}s this run; "
              f"learned ASR={ev['learned_asr']:.4%}, random ASR={ev['random_asr']:.4%}; "
              f"ETA ~{eta/60:.1f} min; elapsed {(time.perf_counter()-start)/60:.1f} min", flush=True)
    print(f"\nDONE: verified all {len(complete)} targeted configurations. Output: {out}", flush=True)


if __name__ == "__main__":
    main()
