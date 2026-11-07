"""Small-scale end-to-end check of the DenseNet + patch + evaluation pipeline.

This is the pre-experiment integration check required before any expensive
run: it exercises the real classifier, the shared patch insertion function,
the placement strategies, and the metric definitions together on a small
validation subset, and asserts the invariants that make later results
trustworthy.

Checks performed:
  1. Frozen classifier   -- eval mode, no parameter requires grad.
  2. Patch bounds        -- patch pixels stay inside [0, 1].
  3. Locality            -- pixels outside the patch are bit-identical.
  4. Gradient flow       -- loss gradients reach patch pixels and nothing else.
  5. End-to-end metrics  -- clean accuracy, untargeted ASR, targeted ASR,
                            across patch sizes and placement strategies.

This uses an UNOPTIMIZED random patch, which is the occlusion control from
the proposal, not an attack. Low ASR here is the expected outcome and says
nothing about attack strength.

Requires attacks.patch.apply_patch (owned by Yirong Xu). Run from the
repository root:
    python scripts/smoke_check_end_to_end.py
"""

import sys

import torch

from datasets.cifar10 import load_cifar10_splits, make_dataloader
from evaluation.evaluator import collect_predictions
from evaluation.metrics import clean_accuracy, targeted_asr, untargeted_asr
from evaluation.placement import corner_placement, center_placement, random_placement
from models.densenet import DenseNet121CIFAR10

IMAGE_SIZE = 32
SUBSET_SIZE = 512
PATCH_SIZES = (3, 5, 7, 16)
SEED = 0


def section(title):
    print(f"\n{title}\n" + "-" * len(title))


def check_frozen(model) -> bool:
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    ok = not model.training and not trainable
    print(f"  eval mode: {not model.training}")
    print(f"  trainable parameters: {len(trainable)}")
    return ok


def check_patch_application(apply_patch, device) -> bool:
    """Patch bounds, locality, and gradient flow on a tiny synthetic batch."""
    torch.manual_seed(SEED)
    images = torch.rand(4, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    patch_size = 5
    patch = torch.rand(3, patch_size, patch_size, device=device, requires_grad=True)
    locations = random_placement(
        4, IMAGE_SIZE, patch_size, generator=torch.Generator().manual_seed(SEED),
    ).to(device)

    patched = apply_patch(images, patch, locations=locations)

    in_bounds = bool((patched >= 0).all() and (patched <= 1).all())
    print(f"  patched pixels within [0, 1]: {in_bounds}")

    # Locality: everything outside the patch footprint must be untouched.
    locality = True
    for index, (top, left) in enumerate(locations.tolist()):
        covered = torch.zeros_like(images[index], dtype=torch.bool)
        covered[:, top:top + patch_size, left:left + patch_size] = True
        if not torch.equal(patched[index][~covered], images[index][~covered]):
            locality = False
        if not torch.equal(patched[index][covered], patch.detach().reshape(-1)):
            locality = False
    print(f"  pixels outside patch unchanged: {locality}")

    # Gradient flow: d(sum)/d(patch pixel) is exactly the number of images,
    # since the shared patch is written once into each image in the batch.
    patched.sum().backward()
    batch_size = images.shape[0]
    grad_reaches_patch = patch.grad is not None and bool((patch.grad != 0).any())
    grad_magnitude_ok = patch.grad is not None and torch.equal(
        patch.grad, torch.full_like(patch.grad, float(batch_size))
    )
    print(f"  gradient reaches patch: {grad_reaches_patch}")
    print(f"  gradient magnitude == batch size ({batch_size}): {grad_magnitude_ok}")

    return in_bounds and locality and grad_reaches_patch and grad_magnitude_ok


def check_gradient_through_classifier(model, apply_patch, device) -> bool:
    """A loss through the frozen classifier must still reach the patch."""
    torch.manual_seed(SEED)
    images = torch.rand(8, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    labels = torch.randint(0, 10, (8,), device=device)
    patch = torch.rand(3, 5, 5, device=device, requires_grad=True)
    locations = corner_placement(8, IMAGE_SIZE, 5).to(device)

    logits = model(apply_patch(images, patch, locations=locations))
    loss = torch.nn.functional.cross_entropy(logits, labels)
    loss.backward()

    reaches = patch.grad is not None and bool((patch.grad != 0).any())
    params_clean = all(p.grad is None for p in model.parameters())
    print(f"  loss value: {loss.item():.4f}")
    print(f"  gradient reaches patch through classifier: {reaches}")
    print(f"  classifier parameters received no gradient: {params_clean}")
    return reaches and params_clean


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Device: {device}")

    try:
        from attacks.patch import apply_patch
    except ImportError:
        print(
            "\nFAIL: attacks.patch.apply_patch is not available on this branch.\n"
            "It is owned by Yirong Xu on the shared attack interface branch and "
            "must be merged before this check can run."
        )
        return 1

    section("1. Classifier frozen")
    model = DenseNet121CIFAR10(pretrained=True).freeze().to(device)
    frozen_ok = check_frozen(model)

    section("2. Patch bounds, locality, gradient flow")
    patch_ok = check_patch_application(apply_patch, device)

    section("3. Gradient flow through the frozen classifier")
    grad_ok = check_gradient_through_classifier(model, apply_patch, device)

    section(f"4. End-to-end metrics on {SUBSET_SIZE} validation images")
    splits = load_cifar10_splits(download=False)
    subset = torch.utils.data.Subset(splits.val, range(SUBSET_SIZE))
    loader = make_dataloader(subset, batch_size=128, shuffle=False, num_workers=0)

    baseline = collect_predictions(model, loader, device=device)
    print(f"  clean accuracy: {clean_accuracy(baseline)}")

    generator = torch.Generator().manual_seed(SEED)
    placements = {
        "corner": lambda n, s=None: corner_placement(n, IMAGE_SIZE, s),
        "center": lambda n, s=None: center_placement(n, IMAGE_SIZE, s),
        "random": lambda n, s=None: random_placement(n, IMAGE_SIZE, s, generator=generator),
    }

    print("\n  Unoptimized random patch (occlusion control, NOT an attack):")
    print(f"  {'size':>5} {'placement':>10} {'untargeted ASR':>24} {'targeted ASR (cls 0)':>26}")
    metrics_ok = True
    for patch_size in PATCH_SIZES:
        torch.manual_seed(SEED)
        patch = torch.rand(3, patch_size, patch_size)
        for name, placement in placements.items():
            record = collect_predictions(
                model, loader, device=device, patch=patch,
                placement=lambda n, s=patch_size, p=placement: p(n, s),
            )
            untargeted = untargeted_asr(record)
            targeted = targeted_asr(record, target_class=0)

            # The clean half of the record must be unaffected by patching.
            if not torch.equal(record.clean_predictions, baseline.clean_predictions):
                metrics_ok = False
            # Denominators must respect the protocol.
            if untargeted.total != clean_accuracy(baseline).successes:
                metrics_ok = False

            print(f"  {patch_size:>5} {name:>10} {str(untargeted):>24} {str(targeted):>26}")

    print(f"\n  clean predictions stable across runs: {metrics_ok}")

    section("Summary")
    results = {
        "classifier frozen": frozen_ok,
        "patch bounds / locality / gradient": patch_ok,
        "gradient through classifier": grad_ok,
        "metric protocol consistency": metrics_ok,
    }
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")

    all_ok = all(results.values())
    print(f"\n{'ALL CHECKS PASSED' if all_ok else 'SOME CHECKS FAILED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
