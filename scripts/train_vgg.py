"""Train CIFAR VGG; --run-epochs limits a pilot without changing the schedule."""

import argparse

from training.vgg import TrainConfig, run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--run-epochs", type=int, default=None)
    parser.add_argument("--resume", default=None)
    args = vars(parser.parse_args())
    run_epochs, resume = args.pop("run_epochs"), args.pop("resume")
    run_training(TrainConfig(**args), run_epochs=run_epochs, resume=resume)


if __name__ == "__main__":
    main()
