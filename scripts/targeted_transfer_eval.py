"""Cross-model transfer of ResNet-trained TARGETED universal patches.

Completes the half of the proposal's transferability study that the
untargeted run left open:

    Transferability  Apply ResNet-trained patches to VGG and DenseNet
    without target-model optimization; measure both attack types.

Patches come from `artifacts/resnet-targeted/`, optimized by Yirong Xu
against the same ResNet-18 checkpoint as the untargeted patches, so targeted
and untargeted results are directly comparable rather than merely adjacent.

Why this is a separate entry point from scripts/transfer_eval.py:

  - The ASR denominator is different. Targeted ASR counts only clean-correct
    images WHOSE TRUE LABEL IS NOT THE TARGET. An image already labelled with
    the target class would otherwise score as a success for a prediction the
    model was supposed to make anyway. The denominator therefore changes with
    the target class, and no single number describes the whole table.

  - The targeted manifest uses a different schema from the untargeted one
    (`patch_size` not `size`, a string `placement`, provenance nested under
    `data`). Teaching one loader both schemas would make it easy to read a
    field from the wrong manifest without noticing.

  - There are 40 patches rather than 4, so filtering by target and size is
    needed in practice.

Run from the repository root:

    python -m scripts.targeted_transfer_eval --model densenet \
        --checkpoint checkpoints/densenet/best.pt \
        --data-root data/cifar10-official \
        --output artifacts/transfer/densenet-targeted-from-resnet.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from datasets.official_cifar10 import OfficialCIFAR10, split_content_hash
from evaluation.records import save_predictions
from evaluation.evaluator import collect_predictions
from evaluation.metrics import clean_accuracy, targeted_asr
from evaluation.placement import fixed_placement
from scripts.transfer_eval import (
    load_receiving_model,
    read_recorded_accuracy,
    sha256,
    load_evaluation_split,
    verify_load_path_on_val,
)

ARTIFACT_DIR = Path("artifacts/resnet-targeted")
IMAGE_SIZE = 32
TENSOR_KEYS = ("learned_patch", "random_patch", "location", "patch_size", "target_class")


def load_targeted_artifacts(artifact_dir: Path, targets=None, sizes=None):
    """Read the targeted manifest and verify every patch against its hash.

    Each patch file also carries the source checkpoint's hash; it is checked
    against the manifest so that a file copied in from a different run cannot
    pass merely by having a self-consistent hash.
    """
    manifest = json.loads((artifact_dir / "manifest.json").read_text())
    source_hash = manifest["source_checkpoint_sha256"]
    entries = []
    for entry in manifest["patches"]:
        if targets is not None and int(entry["target_class"]) not in targets:
            continue
        if sizes is not None and int(entry["patch_size"]) not in sizes:
            continue
        path = artifact_dir / entry["file"]
        actual = sha256(path)
        if actual != entry["sha256"]:
            raise ValueError(
                f"{path} sha256 {actual} does not match the manifest "
                f"({entry['sha256']}); the artifact is not the one documented"
            )
        payload = torch.load(path, map_location="cpu", weights_only=True)
        for key in TENSOR_KEYS:
            if key not in payload:
                raise ValueError(f"{path} is missing {key!r}")
        if int(payload["patch_size"]) != int(entry["patch_size"]):
            raise ValueError(f"{path} patch_size disagrees with the manifest")
        if int(payload["target_class"]) != int(entry["target_class"]):
            raise ValueError(f"{path} target_class disagrees with the manifest")
        embedded = payload.get("checkpoint_sha256")
        if embedded is not None and embedded != source_hash:
            raise ValueError(
                f"{path} was optimized against checkpoint {embedded}, but the "
                f"manifest declares {source_hash}; these patches are not one set"
            )
        entries.append((entry, payload))
    if not entries:
        raise ValueError("no patches matched the requested targets and sizes")
    entries.sort(key=lambda pair: (int(pair[0]["patch_size"]),
                                   int(pair[0]["target_class"])))
    return manifest, entries


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, choices=["densenet", "vgg", "resnet"],
                        help="The receiving model. 'resnet' is the source, so white-box.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data/cifar10-official")
    parser.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    parser.add_argument("--targets", type=int, nargs="+", default=None,
                        help="Target classes to evaluate; default all ten.")
    parser.add_argument("--sizes", type=int, nargs="+", default=None,
                        help="Patch sizes to evaluate; default all in the manifest.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"],
                        help="'test' is the official test batch, for final "
                             "reporting only; it is gated on validation first.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default=None, choices=["cpu", "cuda", "mps"])
    parser.add_argument("--output", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    artifact_dir = Path(args.artifact_dir)
    manifest, entries = load_targeted_artifacts(
        artifact_dir,
        targets=set(args.targets) if args.targets else None,
        sizes=set(args.sizes) if args.sizes else None,
    )
    print(f"Verified {len(entries)} targeted patch artifacts against the manifest.")
    print(f"Source checkpoint: {manifest['source_checkpoint_sha256'][:16]}...")

    provenance = json.loads((Path(args.data_root) / "provenance.json").read_text())
    local_split = sha256(Path(args.data_root) / "split_seed42.npz")
    declared_split = manifest["data"]["provenance"].get("split_file_sha256")
    print(f"Split file bytes match the patch manifest: {declared_split == local_split}")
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
    clean = None
    prediction_cases = {}
    prediction_reference = None
    for entry, payload in entries:
        size = int(payload["patch_size"])
        target = int(payload["target_class"])
        top, left = (int(value) for value in payload["location"])

        def placement(batch_size, top=top, left=left, size=size):
            return fixed_placement(batch_size, IMAGE_SIZE, size, top=top, left=left)

        learned = collect_predictions(model, loader, device=device,
                                      patch=payload["learned_patch"], placement=placement)
        control = collect_predictions(model, loader, device=device,
                                      patch=payload["random_patch"], placement=placement)
        if not torch.equal(learned.clean_predictions, control.clean_predictions):
            raise RuntimeError(
                "clean predictions differ between the two passes; the model is "
                "not deterministic or not frozen, and no ASR below is valid"
            )

        prediction_cases[f"target-{target}-size-{size}-learned"] = \
            learned.patched_predictions
        prediction_cases[f"target-{target}-size-{size}-control"] = \
            control.patched_predictions
        if prediction_reference is None:
            prediction_reference = learned

        if clean is None:
            clean = clean_accuracy(learned)
            print(f"Clean accuracy: {clean}")
            recorded = read_recorded_accuracy(args.checkpoint)
            if args.split == "test":
                print("  (test split: the load path was verified on validation above)")
            elif recorded is None:
                print("  (checkpoint records no accuracy; load path unverified)")
            elif clean.rate is None or abs(clean.rate - recorded) > 1e-4:
                print(
                    f"  MISMATCH: owner recorded {recorded:.4f}, we measure "
                    f"{clean.rate}. Stopping: the model is not loaded as its "
                    "owner trained it, so no ASR here would be valid."
                )
                return 1
            else:
                print(f"  Load path verified against the recorded {recorded:.4f}.")
            print(
                "\nThe denominator below excludes images whose true label already "
                "equals\nthe target, so it changes with the target class.\n"
            )
            print(f"{'size':>5} {'target':>7} {'learned ASR':>22} {'random ASR':>22} {'gap':>9}")

        learned_asr = targeted_asr(learned, target)
        control_asr = targeted_asr(control, target)
        gap = (
            (learned_asr.rate - control_asr.rate) * 100
            if learned_asr.rate is not None and control_asr.rate is not None else None
        )
        print(f"{size:>5} {target:>7} {str(learned_asr):>22} {str(control_asr):>22} "
              f"{'n/a' if gap is None else f'{gap:+.2f}pp':>9}")

        results.append({
            "patch_size": size,
            "target_class": target,
            "location": [top, left],
            "clean_accuracy": {"successes": clean.successes, "total": clean.total,
                               "rate": clean.rate},
            "learned_patch_asr": {"successes": learned_asr.successes,
                                  "total": learned_asr.total, "rate": learned_asr.rate},
            "random_patch_asr": {"successes": control_asr.successes,
                                 "total": control_asr.total, "rate": control_asr.rate},
            "source_white_box_asr": entry.get("learned_asr"),
        })

    print(
        "\nThe random-patch column is an occlusion control, not an attack. A "
        "random patch\nrarely produces one specific class, so targeted controls "
        "are near zero and the\nlearned column should NOT be read as if the "
        "control were a meaningful baseline\nthe way it is for untargeted ASR."
    )
    if not is_source:
        print(
            "These are transfer numbers: the patches were never optimized "
            "against this model."
        )

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({
            "receiving_model": args.model,
            "attack_type": "targeted",
            "setting": "white_box_source" if is_source else "transfer",
            "source_model": manifest["source_model"],
            "source_checkpoint_sha256": manifest["source_checkpoint_sha256"],
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": sha256(args.checkpoint),
            "split": args.split,
            "split_images": len(dataset),
            "split_file_sha256": local_split,
            # Portable across machines, unlike split_file_sha256 above: two
            # runs that agree here evaluated the same images whatever their
            # NumPy version or platform wrote into the archive.
            "split_content_sha256": split_content_hash(args.data_root),
            "dataset_provenance": provenance,
            "patch_manifest_optimization": manifest["optimization"],
            "placement_policy": manifest["placement"],
            "asr_denominator": manifest["asr_denominator"],
            "patch_seed": manifest["optimization"].get("seed"),
            "artifact_dir": str(artifact_dir),
            "patch_sha256": {f"target-{entry['target_class']}-size-{entry['patch_size']}":
                             entry["sha256"] for entry, _ in entries},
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
                "experiment": "targeted_transfer",
                "receiving_model": args.model,
                "split": args.split,
                "patch_seed": manifest["optimization"].get("seed"),
                "checkpoint_sha256": sha256(args.checkpoint),
                "split_content_sha256": split_content_hash(args.data_root),
                "source_model": manifest["source_model"],
            },
        )
        print(f"Wrote {len(prediction_cases)} prediction vectors to {written}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
