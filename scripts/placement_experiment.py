"""The proposal's placement extension: fixed versus randomized placement training.

Proposal text this implements, verbatim:

    Extension  Compare fixed-placement and random-placement training at
    selected sizes. Evaluate both on matched fixed and unseen positions,
    with the same optimization budget.

Design, and the reasoning behind each choice:

  - TWO TRAINING ARMS per patch size. The "fixed" arm trains at the
    bottom-right corner, matching how every patch in artifacts/ was made.
    The "random" arm draws an independent position per image per step.

  - ONE OPTIMIZATION BUDGET. Both arms use the same steps, learning rate,
    batch size, seed and patch initialization, because the proposal requires
    it and because a difference in budget would be indistinguishable in the
    results from a difference in placement policy.

    --random-arm-steps deliberately breaks that symmetry, and is NOT a way
    to produce the proposal's comparison. It exists for one follow-up
    question raised by the equal-budget run: at 16x16 the fixed arm beat the
    random arm at unseen positions, reversing the hypothesis, and one
    explanation is that the random arm is merely under-trained -- it
    optimizes a harder objective (one patch for many positions) on the same
    number of steps. Giving ONLY the random arm more steps makes this a
    one-sided test:

      random arm still loses with a larger budget  -> the reversal is not a
          budget artifact, and the equal-budget conclusion stands.
      random arm catches up                        -> the reversal may be a
          budget artifact, and the equal-budget result must be reported with
          that caveat.

    A run in this mode records shared_by_both_arms: false, and
    scripts/plot_placement.py refuses it, so it can never be mistaken for
    the headline figure.

  - A HELD-OUT POSITION BLOCK. The random arm does NOT draw from every valid
    position: a block in the top-left is withheld from training, and the
    random arm trains on the bottom-right square of positions whose
    coordinates are both past the block (see training_placement for the
    exact counts; the L-shaped strips between are used by neither arm).
    Without this
    the phrase "unseen positions" would be false for the random arm, which
    would otherwise have trained on everything, and the comparison would
    quietly reduce to "in-distribution versus out-of-distribution" with only
    one arm out of distribution. Holding positions out makes "unseen" mean
    the same thing for both arms.

  - TWO EVALUATION CONDITIONS, matching the proposal's two:
      matched_fixed : the bottom-right corner the fixed arm trained at.
      held_out      : positions withheld from both arms during training.

  - A MATCHED OCCLUSION CONTROL everywhere. The control is the unchanged
    patch initialization at the same size and the same positions, so every
    reported gap isolates optimization from occlusion. At the sizes studied
    here this matters enormously: a random 16x16 patch already flips a fifth
    of the validation set.

The hypothesis under test is that random-placement training buys robustness
to position at some cost in peak strength. The experiment can refute it: if
the random arm is worse everywhere, including on held-out positions, then
randomization bought nothing.

Run from the repository root:

    python -m scripts.placement_experiment \
        --checkpoint results/densenet-seed42/best.pt \
        --data-root data/cifar10-official \
        --sizes 7 16 \
        --output artifacts/placement/densenet-placement.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

from attacks.train_untargeted import train_untargeted_patch
from datasets.official_cifar10 import OfficialCIFAR10, split_content_hash
from evaluation.evaluator import collect_predictions
from evaluation.metrics import clean_accuracy, untargeted_asr
from evaluation.records import save_patch, save_predictions
from evaluation.placement import fixed_placement, valid_range

IMAGE_SIZE = 32


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def held_out_limit(image_size: int, patch_size: int, fraction: float) -> int:
    """How many leading rows/columns of placement space to withhold.

    At least one and strictly fewer than the valid range, so that both the
    held-out set and the training set are non-empty whatever the size.
    """
    limit = valid_range(image_size, patch_size)
    withheld = int(round(limit * fraction))
    return max(1, min(withheld, limit - 1))


def training_placement(patch_size: int, withheld: int, generator: torch.Generator):
    """Uniform over the bottom-right (limit - withheld)^2 square of positions.

    Each coordinate is drawn independently from [withheld, limit), so the
    training region is the square whose top-left corner is (withheld,
    withheld) -- NOT the full complement of the held-out block. The L-shaped
    strips with exactly one coordinate below `withheld` (top rows with
    column >= withheld, left columns with row >= withheld) are used by
    neither arm: at 7x7 that is 400 training positions out of 676 valid
    (640 would be the complement of the 6x6 held-out square; 240 strip
    positions are unused), at 16x16 it is 169 of 289 (273 complement; 104
    unused). This keeps the training region strictly further from the
    held-out block than the complement would, which makes the held-out
    evaluation a harder test for the random arm, not an easier one.

    Rejection-free: coordinates are drawn from the allowed span and shifted
    past the withheld block, so every draw is usable and the distribution
    stays exactly uniform over the training square.
    """
    limit = valid_range(IMAGE_SIZE, patch_size)
    span = limit - withheld

    def policy(batch_size: int) -> torch.Tensor:
        drawn = torch.randint(0, span, (batch_size, 2), dtype=torch.long,
                              generator=generator)
        return drawn + withheld

    return policy


def held_out_placement(patch_size: int, withheld: int, generator: torch.Generator):
    """Uniform over the withheld block: positions neither arm trained on."""

    def policy(batch_size: int) -> torch.Tensor:
        return torch.randint(0, withheld, (batch_size, 2), dtype=torch.long,
                             generator=generator)

    return policy


def evaluate(model, loader, device, patch, placement):
    record = collect_predictions(model, loader, device=device, patch=patch,
                                 placement=placement)
    return record, untargeted_asr(record)


def rate_payload(rate):
    return {"successes": rate.successes, "total": rate.total, "rate": rate.rate}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data/cifar10-official")
    parser.add_argument("--model", default="densenet", choices=["densenet", "vgg", "resnet"])
    parser.add_argument("--sizes", type=int, nargs="+", default=[7, 16])
    parser.add_argument("--steps", type=int, default=500,
                        help="Shared by both arms; the proposal requires one budget.")
    parser.add_argument("--random-arm-steps", type=int, default=None,
                        help="Give ONLY the random arm this many steps, breaking "
                             "the shared budget. For testing whether the 16x16 "
                             "reversal is an under-training artifact; not the "
                             "proposal's comparison. See the module docstring.")
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--held-out-fraction", type=float, default=0.25,
                        help="Share of each placement axis withheld from training.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default=None, choices=["cpu", "cuda", "mps"])
    parser.add_argument("--output", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    from scripts.transfer_eval import load_receiving_model, read_recorded_accuracy

    model = load_receiving_model(args.model, args.checkpoint, device)

    train_set = OfficialCIFAR10(args.data_root, "train")
    val_set = OfficialCIFAR10(args.data_root, "val")
    def make_train_loader():
        """A loader reseeded from scratch, built once per training arm.

        Sharing one loader across the two arms would advance its shuffle
        state, so the second arm would train on a different image order than
        the first. The arms would then differ by data order as well as by
        placement policy, and the experiment could not attribute the result
        to placement. Rebuilding from the same seed gives both arms the
        identical training-row sequence.
        """
        return torch.utils.data.DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, drop_last=True,
            generator=torch.Generator().manual_seed(args.seed),
        )

    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=args.eval_batch_size, shuffle=False,
        num_workers=args.num_workers,
    )

    # Same gate as the transfer runs: if the owner's recorded accuracy does
    # not reproduce, the model is not loaded as it was trained and no ASR
    # below would mean anything.
    clean = clean_accuracy(collect_predictions(model, val_loader, device=device))
    recorded = read_recorded_accuracy(args.checkpoint)
    print(f"Clean accuracy: {clean}")
    if recorded is not None:
        if clean.rate is None or abs(clean.rate - recorded) > 1e-4:
            print(f"  MISMATCH: owner recorded {recorded:.4f}, we measure {clean.rate}. Stopping.")
            return 1
        print(f"  Load path verified against the recorded {recorded:.4f}.")
    else:
        print("  (checkpoint records no accuracy; load path unverified)")

    print(f"Split CONTENT hash (portable, compare across machines): "
          f"{split_content_hash(args.data_root)}")
    print(f"\nASR denominator is this model's clean-correct images: n={clean.successes}")
    if args.random_arm_steps is None:
        print(f"Optimization budget shared by both arms: {args.steps} steps, "
              f"lr {args.learning_rate}, batch {args.batch_size}, seed {args.seed}\n")
    else:
        print(f"BUDGET PROBE -- arms NOT equally budgeted: fixed {args.steps} "
              f"steps, random {args.random_arm_steps} steps,\n"
              f"  lr {args.learning_rate}, batch {args.batch_size}, "
              f"seed {args.seed}. This is a one-sided test of under-training,\n"
              f"  not the proposal's comparison; plot_placement will refuse "
              f"this file.\n")

    # Provenance stamped into every patch and prediction file, so a stray
    # copy is still traceable to the run that made it.
    run_provenance = {
        "experiment": "placement_extension",
        "model": args.model,
        "checkpoint_sha256": sha256(args.checkpoint),
        "split_content_sha256": split_content_hash(args.data_root),
        "seed": args.seed,
        "steps": args.steps,
        "random_arm_steps": args.random_arm_steps,
    }
    output_path = Path(args.output) if args.output else None
    patch_dir = (output_path.parent / "patches" / output_path.stem
                 if output_path else Path("artifacts/placement/patches/unnamed"))
    prediction_cases = {}
    prediction_labels = []

    results = []
    for size in args.sizes:
        limit = valid_range(IMAGE_SIZE, size)
        withheld = held_out_limit(IMAGE_SIZE, size, args.held_out_fraction)
        corner = IMAGE_SIZE - size
        print(f"=== patch size {size} ===")
        print(f"  valid placements per axis: 0..{limit - 1}")
        print(f"  withheld from training:    0..{withheld - 1}  (both arms)")
        print(f"  fixed arm trains at:       ({corner},{corner})")

        arms = {}
        for arm in ("fixed", "random"):
            arm_steps = (
                args.random_arm_steps
                if arm == "random" and args.random_arm_steps is not None
                else args.steps
            )
            print(f"  training the {arm}-placement arm ... ({arm_steps} steps)")
            kwargs = {"location": (corner, corner)} if arm == "fixed" else {
                "placement": training_placement(
                    size, withheld, torch.Generator().manual_seed(args.seed)),
            }
            arms[arm] = train_untargeted_patch(
                model, make_train_loader(), patch_size=size, device=device,
                steps=arm_steps, learning_rate=args.learning_rate,
                seed=args.seed, log_every=max(1, arm_steps // 4), **kwargs,
            )

        # The two arms must start from the same initialization, otherwise a
        # difference between them could come from the draw rather than the
        # placement policy.
        if not torch.equal(arms["fixed"].random_patch, arms["random"].random_patch):
            raise RuntimeError(
                "the two arms started from different initializations; the "
                "comparison would confound initialization with placement"
            )

        def make_placement(condition, size=size, corner=corner, withheld=withheld):
            """A FRESH placement policy for every single evaluation pass.

            The held-out policy is stateful: it consumes a generator. Reusing
            one policy across passes would hand each pass a different sequence
            of positions, so a difference between two patches could come from
            the positions they happened to meet rather than from the patches.
            Rebuilding from the same seed makes every pass see identical
            positions in identical order.
            """
            if condition == "matched_fixed":
                return lambda n: fixed_placement(n, IMAGE_SIZE, size,
                                                 top=corner, left=corner)
            return held_out_placement(
                size, withheld, torch.Generator().manual_seed(args.seed + 1))

        # The patches themselves, which earlier runs discarded. They are
        # deterministic from --seed, but a listed deliverable should not
        # require re-running a GPU job to look at.
        for arm in ("fixed", "random"):
            for kind, tensor in (("learned", arms[arm].learned_patch),
                                 ("control", arms[arm].random_patch)):
                save_patch(
                    patch_dir / f"size-{size}-{arm}-{kind}.pt", tensor,
                    provenance={**run_provenance, "patch_size": size,
                                "arm": f"{arm}_arm", "kind": kind},
                )

        for condition in ("matched_fixed", "held_out"):
            row = {"patch_size": size, "condition": condition,
                   "held_out_limit": withheld, "valid_limit": limit,
                   "clean_accuracy": rate_payload(clean)}
            for arm in ("fixed", "random"):
                learned_record, learned = evaluate(
                    model, val_loader, device, arms[arm].learned_patch,
                    make_placement(condition))
                control_record, control = evaluate(
                    model, val_loader, device, arms[arm].random_patch,
                    make_placement(condition))
                prediction_cases[f"size-{size}-{condition}-{arm}-learned"] = \
                    learned_record.patched_predictions
                prediction_cases[f"size-{size}-{condition}-{arm}-control"] = \
                    control_record.patched_predictions
                prediction_labels.append(learned_record)
                row[f"{arm}_arm"] = {
                    "learned": rate_payload(learned),
                    "control": rate_payload(control),
                    "gap_pp": (None if learned.rate is None or control.rate is None
                               else (learned.rate - control.rate) * 100),
                }
                print(f"  {condition:>14} | {arm:>6} arm | learned {learned} | "
                      f"control {control} | gap {row[f'{arm}_arm']['gap_pp']:+.2f}pp")
            results.append(row)
        print()

    print("Read each learned ASR against its own control, never against zero: "
          "at these sizes occlusion alone is already a strong attack.")

    if output_path is not None:
        reference = prediction_labels[0]
        # Every pass ran the same frozen model over the same unshuffled
        # loader, so the clean predictions must be identical across all of
        # them. Checking before writing means a saved file can never pair
        # one pass's labels with another's patched predictions.
        for record in prediction_labels[1:]:
            if not torch.equal(record.clean_predictions,
                               reference.clean_predictions):
                raise RuntimeError(
                    "clean predictions differ between evaluation passes; the "
                    "model is not frozen and no result here is valid"
                )
        written = save_predictions(
            output_path.parent / "predictions" / f"{output_path.stem}.npz",
            labels=reference.labels,
            clean_predictions=reference.clean_predictions,
            cases=prediction_cases,
            provenance=run_provenance,
        )
        print(f"\nWrote {len(prediction_cases)} prediction vectors to {written}")
        print(f"Wrote patch tensors and images to {patch_dir}")

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({
            "experiment": "placement_extension",
            "model": args.model,
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": sha256(args.checkpoint),
            "split": "val",
            "split_images": len(val_set),
            "split_file_sha256": sha256(Path(args.data_root) / "split_seed42.npz"),
            # Portable across machines, unlike split_file_sha256 above: two
            # runs that agree here evaluated the same images whatever their
            # NumPy version or platform wrote into the archive.
            "split_content_sha256": split_content_hash(args.data_root),
            "dataset_provenance": json.loads(
                (Path(args.data_root) / "provenance.json").read_text()),
            "optimization": {
                "steps": args.steps, "learning_rate": args.learning_rate,
                "batch_size": args.batch_size, "seed": args.seed,
                "optimizer": "Adam",
                "shared_by_both_arms": args.random_arm_steps is None,
                "fixed_arm_steps": args.steps,
                "random_arm_steps": (args.steps if args.random_arm_steps is None
                                     else args.random_arm_steps),
                **({} if args.random_arm_steps is None else {
                    "budget_probe": (
                        "The random arm was given more steps than the fixed arm "
                        "ON PURPOSE. This run is a one-sided test of whether the "
                        "equal-budget 16x16 reversal is an under-training "
                        "artifact; it is NOT the proposal's comparison and must "
                        "not be reported as it."
                    ),
                }),
            },
            "held_out_fraction": args.held_out_fraction,
            "official_test_evaluated": False,
            "results": results,
        }, indent=2))
        print(f"\nWrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
