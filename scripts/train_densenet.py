"""Train the CIFAR-10 DenseNet-BC baseline from scratch.

Prerequisite: the shared official dataset must already be prepared, i.e.
`<data-root>` contains `provenance.json` and `split_seed42.npz` written by
`datasets.official_cifar10`. See docs/densenet-baseline-notes.md section 7.

Run from the repository root:

    python -m scripts.train_densenet --device cuda \
        --data-root data/cifar10 --output-dir results/densenet-seed42

On a GPU this takes roughly one to two hours at the default 100 epochs.
Use --max-epochs 1 --subset 256 for a fast end-to-end smoke check.
"""

import argparse
import sys

import torch

from training.densenet import TrainConfig, run_training


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-root", default="data/cifar10")
    parser.add_argument("--output-dir", default="results/densenet-seed42")
    parser.add_argument("--device", default=None, choices=["cpu", "cuda", "mps"])
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument(
        "--resume", action="store_true",
        help="Continue from <output-dir>/last.pt if present (per-epoch granularity).",
    )
    parser.add_argument(
        "--no-deterministic", action="store_true",
        help="Allow faster nondeterministic kernels; records the choice in the checkpoint.",
    )
    return parser.parse_args(argv)


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main(argv=None):
    args = parse_args(argv)
    device = args.device or default_device()
    print(f"Device: {device}")

    config = TrainConfig(
        data_root=args.data_root,
        output_dir=args.output_dir,
        device=device,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        seed=args.seed,
        num_workers=args.num_workers,
        deterministic=not args.no_deterministic,
        log_every=args.log_every,
    )
    run_training(config, resume=args.resume)
    return 0


if __name__ == "__main__":
    sys.exit(main())
