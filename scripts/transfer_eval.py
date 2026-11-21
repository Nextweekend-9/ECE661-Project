"""Cross-model transfer evaluation for ResNet-trained universal patches.

Applies the patches in `artifacts/resnet-untargeted/` to a receiving model
WITHOUT any optimization against that model, which is the transfer setting
the proposal specifies. Reports untargeted ASR for each learned patch and
for its matched random control, at every committed patch size.

Protocol, following proposal section 6 and docs/resnet-untargeted.md:

  - The denominator is the RECEIVING model's own clean-correct images. It is
    recomputed per model; the source model's denominator is never reused.
  - The learned patch and its random control share one eligibility mask and
    one placement, so their difference isolates the optimization rather than
    the occlusion.
  - Every rate is reported as an explicit numerator over a denominator. An
    empty denominator is reported as n/a, never as 0.0.
  - Placement is the fixed bottom-right coordinate recorded in each
    artifact, matching how the patch was optimized. Evaluating at a
    different location would measure placement sensitivity, which is a
    separate experiment.

The random control is an occlusion baseline, not an attack. A learned patch
that barely exceeds its control has not demonstrated transfer.

Run from the repository root:

    python -m scripts.transfer_eval \
        --model densenet --checkpoint results/densenet-seed42/best.pt \
        --data-root data/cifar10-official \
        --output results/transfer/densenet-from-resnet.json

Final evaluation adds `--split test`, which reads the official test batch
through `datasets.official_test`. The recorded-accuracy load-path gate is a
VALIDATION number, so in test mode it is checked on the validation split
first, and the test split is evaluated only if it passes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from datasets.official_cifar10 import OfficialCIFAR10, split_content_hash
from evaluation.records import save_predictions
from evaluation.evaluator import collect_predictions
from evaluation.metrics import clean_accuracy, untargeted_asr
from evaluation.placement import fixed_placement

ARTIFACT_DIR = Path("artifacts/resnet-untargeted")
IMAGE_SIZE = 32
SOURCE_MODEL = "cifar_adapted_torchvision_resnet18"


def load_receiving_model(name: str, checkpoint: str, device):
    """Load the model the patches are transferred TO, frozen for evaluation."""
    if name == "densenet":
        from models.densenet import load_trained_densenet

        return load_trained_densenet(checkpoint, device=device)
    if name == "vgg":
        # Felix Xu's VGG16-BN. His checkpoints store the weights under
        # "model_state", not the "model_state_dict" my own training writes.
        from models.vgg import VGG16BN

        return _load_teammate_checkpoint(VGG16BN(), checkpoint, device)
    if name == "resnet":
        # Yirong Xu's ResNet-18. This is the SOURCE model, so its numbers are
        # white-box, not transfer. Included as the reference row.
        from models.resnet import CIFARResNet18

        return _load_teammate_checkpoint(CIFARResNet18(), checkpoint, device)
    raise ValueError(f"unknown model {name!r}")


STATE_KEYS = ("model_state", "model_state_dict", "state_dict")


def _load_teammate_checkpoint(model, checkpoint, device):
    """Load a teammate's checkpoint, tolerating their state-dict key name.

    Loads strictly: a missing or unexpected parameter means the architecture
    does not match the weights, and silently tolerating that would produce
    plausible-looking ASR numbers from a partly random model.
    """
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"{checkpoint} is not a checkpoint dict")
    present = [key for key in STATE_KEYS if key in payload]
    if not present:
        # A bare state_dict, saved without a wrapper.
        state = payload
    else:
        state = payload[present[0]]
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


def read_recorded_accuracy(checkpoint):
    """The validation accuracy the owner recorded, for a load-path check."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        return None
    for key in ("best_val_accuracy", "val_accuracy", "best_accuracy"):
        if key in payload:
            return float(payload[key])
    return None


def load_evaluation_split(data_root, split):
    """The dataset to evaluate on, plus test provenance when it is the test split.

    The official test batch comes from a separate module so that the
    training/validation adapter never touches it.
    """
    if split == "test":
        from datasets.official_test import OfficialCIFAR10Test

        dataset = OfficialCIFAR10Test(data_root)
        return dataset, dataset.provenance
    return OfficialCIFAR10(data_root, split), None


def verify_load_path_on_val(model, data_root, checkpoint, device,
                            batch_size=256, num_workers=2):
    """Reproduce the owner's recorded validation accuracy, or refuse.

    Used before a test-split evaluation, where the evaluated split cannot
    serve as the gate because no test accuracy was ever recorded. Returns
    the measured validation accuracy record on success, None on failure.
    """
    recorded = read_recorded_accuracy(checkpoint)
    val_loader = torch.utils.data.DataLoader(
        OfficialCIFAR10(data_root, "val"), batch_size=batch_size,
        shuffle=False, num_workers=num_workers)
    clean = clean_accuracy(collect_predictions(model, val_loader, device=device))
    print(f"Validation clean accuracy (load-path gate): {clean}")
    if recorded is None:
        print("  STOP: the checkpoint records no validation accuracy, so the "
              "load path cannot be verified before touching the test split.")
        return None
    if clean.rate is None or abs(clean.rate - recorded) > 1e-4:
        print(f"  MISMATCH: owner recorded {recorded:.4f}, we measure "
              f"{clean.rate}. The test split will not be evaluated.")
        return None
    print(f"  Load path verified against the recorded {recorded:.4f}.")
    return clean


def manifest_split_file_hash(manifest):
    """The split-file hash a patch manifest declares, across manifest layouts."""
    if "dataset_provenance" in manifest:
        return manifest["dataset_provenance"].get("split_file_sha256")
    return manifest.get("data", {}).get("provenance", {}).get("split_file_sha256")


def manifest_placement_policy(manifest):
    placement = manifest.get("placement")
    return placement.get("policy") if isinstance(placement, dict) else placement


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_artifacts(artifact_dir: Path):
    """Read the manifest and verify every patch file against its hash."""
    manifest = json.loads((artifact_dir / "manifest.json").read_text())
    entries = []
    for entry in manifest["patches"]:
        path = artifact_dir / entry["file"]
        actual = sha256(path)
        if actual != entry["sha256"]:
            raise ValueError(
                f"{path} sha256 {actual} does not match the manifest "
                f"({entry['sha256']}); the artifact is not the one documented"
            )
        payload = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("learned_patch", "random_patch", "location", "patch_size"):
            if key not in payload:
                raise ValueError(f"{path} is missing {key!r}")
        if int(payload["patch_size"]) != int(entry["size"]):
            raise ValueError(f"{path} patch_size disagrees with the manifest")
        entries.append((entry, payload))
    entries.sort(key=lambda pair: int(pair[0]["size"]))
    return manifest, entries


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, choices=["densenet", "vgg", "resnet"],
                        help="The receiving model. 'resnet' is the source, so white-box.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data/cifar10-official")
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    parser.add_argument("--split", default="val", choices=["train", "val", "test"],
                        help="'test' is the official test batch, for final "
                             "reporting only; it is gated on validation first.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default=None, choices=["cpu", "cuda", "mps"])
    parser.add_argument("--output", default=None, help="Optional JSON results path.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    artifact_dir = Path(args.artifact_dir)
    manifest, entries = load_artifacts(artifact_dir)
    print(f"Verified {len(entries)} patch artifacts against the manifest.")

    # The patches were optimized on one specific split, so a different split
    # here would make these numbers incomparable. But the manifest fingerprints
    # the split by hashing split_seed42.npz, and those bytes are not portable:
    # np.savez writes a zip, and Python's zipfile stamps members with a create
    # system field of 0 on Windows and 3 elsewhere, so the same indices hash
    # differently across platforms. A byte mismatch is thus inconclusive, not
    # proof of a different split, so it is reported rather than treated as
    # fatal. The real gate is the recorded-accuracy check
    # below, which reproduces a number the checkpoint's owner measured on
    # THEIR validation split and so tests the split itself.
    provenance = json.loads((Path(args.data_root) / "provenance.json").read_text())
    expected_split = manifest_split_file_hash(manifest)
    actual_split = sha256(Path(args.data_root) / "split_seed42.npz")
    split_bytes_match = expected_split == actual_split
    print(f"Split file bytes match the patch manifest: {split_bytes_match}")
    if not split_bytes_match:
        print(
            f"  manifest: {expected_split}\n  local:    {actual_split}\n"
            f"  local NumPy {np.__version__}, platform {sys.platform}. Expected\n"
            "  when the manifest was written on another platform, and\n"
            "  inconclusive on its own. The recorded-accuracy check below\n"
            "  decides; run scripts/diagnose_split.py for the full comparison."
        )
    print(f"Split CONTENT hash (portable, compare across machines): "
          f"{split_content_hash(args.data_root)}")

    dataset, test_provenance = load_evaluation_split(args.data_root, args.split)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
    )
    model = load_receiving_model(args.model, args.checkpoint, device)
    validation_gate = None
    if args.split == "test":
        validation_gate = verify_load_path_on_val(
            model, args.data_root, args.checkpoint, device,
            args.batch_size, args.num_workers)
        if validation_gate is None:
            return 1
    is_source = args.model == "resnet"
    setting = "white-box (source model)" if is_source else "transfer"
    print(f"\nReceiving model: {args.model}  [{setting}]")
    print(f"Split: {args.split}  ({len(dataset)} images)\n")

    results = []
    clean_reference = None
    prediction_cases = {}
    prediction_reference = None
    for entry, payload in entries:
        size = int(entry["size"])
        top, left = (int(value) for value in payload["location"])

        def placement(batch_size, top=top, left=left, size=size):
            return fixed_placement(batch_size, IMAGE_SIZE, size, top=top, left=left)

        learned = collect_predictions(
            model, loader, device=device,
            patch=payload["learned_patch"], placement=placement,
        )
        control = collect_predictions(
            model, loader, device=device,
            patch=payload["random_patch"], placement=placement,
        )

        # Both records come from the same model and loader, so their clean
        # predictions must agree. If they do not, the model is not frozen.
        if not torch.equal(learned.clean_predictions, control.clean_predictions):
            raise RuntimeError(
                "clean predictions differ between the two passes; the model is "
                "not deterministic or not frozen, and no ASR below is valid"
            )

        clean = clean_accuracy(learned)
        if clean_reference is None:
            clean_reference = clean
            print(f"Clean accuracy: {clean}")
            # Cross-check against the number the checkpoint's owner recorded.
            # A mismatch means we loaded or preprocessed their model wrongly,
            # and every ASR below would be measured on the wrong model.
            recorded = read_recorded_accuracy(args.checkpoint)
            if args.split == "test":
                print("  (test split: the load path was verified on validation above)")
            elif recorded is None and not split_bytes_match:
                print(
                    "  STOP: the split file bytes do not match the manifest and "
                    "this checkpoint\n  records no accuracy, so there is no way "
                    "to confirm the split is the team's.\n  Obtain the team's "
                    "split_seed42.npz, or use a checkpoint that records one."
                )
                return 1
            elif recorded is None:
                print("  (checkpoint records no accuracy; split bytes matched instead)")
            elif clean.rate is None or abs(clean.rate - recorded) > 1e-4:
                print(
                    f"  MISMATCH: owner recorded {recorded:.4f}, we measure "
                    f"{clean.rate}. Stopping: the model is not loaded as its "
                    "owner trained it, so no ASR here would be valid."
                )
                return 1
            else:
                print(f"  Load path verified against the recorded {recorded:.4f}.")
            print(f"{'size':>5}  {'location':>10}  {'learned ASR':>22}  {'random ASR':>22}  {'gap':>8}")

        prediction_cases[f"size-{size}-learned"] = learned.patched_predictions
        prediction_cases[f"size-{size}-control"] = control.patched_predictions
        if prediction_reference is None:
            prediction_reference = learned

        learned_asr = untargeted_asr(learned)
        control_asr = untargeted_asr(control)
        gap = (
            f"{(learned_asr.rate - control_asr.rate) * 100:+.2f}pp"
            if learned_asr.rate is not None and control_asr.rate is not None else "n/a"
        )
        print(f"{size:>5}  {f'({top},{left})':>10}  {str(learned_asr):>22}  {str(control_asr):>22}  {gap:>8}")

        results.append({
            "patch_size": size,
            "location": [top, left],
            "clean_accuracy": {"successes": clean.successes, "total": clean.total,
                               "rate": clean.rate},
            "learned_patch_asr": {"successes": learned_asr.successes,
                                  "total": learned_asr.total, "rate": learned_asr.rate},
            "random_patch_asr": {"successes": control_asr.successes,
                                 "total": control_asr.total, "rate": control_asr.rate},
        })

    print(
        "\nThe random-patch column is an occlusion control, not an attack. "
        "Read each learned ASR against its own control, not against zero."
    )
    if not is_source:
        print(
            "These are transfer numbers: the patches were optimized against "
            f"{SOURCE_MODEL} and were never optimized against this model. Low "
            "transfer is a result to report and analyze, not an implementation bug."
        )

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({
            "receiving_model": args.model,
            "setting": "white_box_source" if is_source else "transfer",
            "source_model": SOURCE_MODEL,
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": sha256(args.checkpoint),
            "split": args.split,
            "split_images": len(dataset),
            "split_file_sha256": actual_split,
            # Portable across machines, unlike split_file_sha256 above: two
            # runs that agree here evaluated the same images whatever their
            # NumPy version or platform wrote into the archive.
            "split_content_sha256": split_content_hash(args.data_root),
            "dataset_provenance": provenance,
            "patch_manifest_optimization": manifest["optimization"],
            "patch_seed": manifest["optimization"].get("seed"),
            "artifact_dir": str(artifact_dir),
            "patch_sha256": {str(entry["size"]): entry["sha256"] for entry, _ in entries},
            "placement_policy": manifest_placement_policy(manifest),
            "official_test_evaluated": args.split == "test",
            "test_provenance": test_provenance,
            "validation_load_path_gate": (None if validation_gate is None else {
                "successes": validation_gate.successes,
                "total": validation_gate.total, "rate": validation_gate.rate}),
            "results": results,
        }, indent=2))
        print(f"\nWrote {output}")
        written = save_predictions(
            output.parent / "predictions" / f"{output.stem}.npz",
            labels=prediction_reference.labels,
            clean_predictions=prediction_reference.clean_predictions,
            cases=prediction_cases,
            provenance={
                "experiment": "untargeted_transfer",
                "receiving_model": args.model,
                "split": args.split,
                "patch_seed": manifest["optimization"].get("seed"),
                "checkpoint_sha256": sha256(args.checkpoint),
                "split_content_sha256": split_content_hash(args.data_root),
                "source_model": SOURCE_MODEL,
            },
        )
        print(f"Wrote {len(prediction_cases)} prediction vectors to {written}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
