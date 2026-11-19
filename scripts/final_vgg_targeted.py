"""Evaluate the documented VGG targeted patches on the official test batch."""

import argparse
import csv
import hashlib
import json
import pickle
import statistics
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, TensorDataset, Subset

from attacks.patch import apply_patch
from datasets.official_cifar10 import CLASS_NAMES, sha256
from evaluation.evaluator import collect_predictions
from evaluation.metrics import clean_accuracy, targeted_asr
from evaluation.placement import fixed_placement
from models import VGG16BN
from training.vgg import load_checkpoint


ARCHIVE_HASH = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
SIZES = (3, 5, 7, 16)


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    out = Path(args.output)
    if out.resolve() != Path("final_results/vgg/targeted").resolve():
        raise ValueError("Output must be final_results/vgg/targeted")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Output directory is not empty; inspect existing files first")
    root = Path(args.experiment)
    checkpoint = root / "training/best.pt"
    checkpoint_hash = sha256(checkpoint)
    plan = json.loads((root / "targeted/plan.json").read_text(encoding="utf-8"))
    cases = []
    for item in plan["configurations"]:
        t, s, seed = (item[x] for x in ("target", "size", "seed"))
        case = root / "targeted" / f"target_{t}_size_{s}_seed_{seed}"
        config = json.loads((case / "config.json").read_text(encoding="utf-8"))
        val = json.loads((case / "summary.json").read_text(encoding="utf-8"))
        path = case / "patch.pt"
        if sha256(path) != val["patch_file_sha256"] or checkpoint_hash != config["checkpoint_sha256"] or checkpoint_hash != val["model_checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {case}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        embedded = payload["config"]
        fields = ("target_class", "patch_size", "seed", "top", "left", "checkpoint_sha256", "split_sha256", "augmentation", "steps", "batch_size", "learning_rate")
        if (config["target_class"], config["patch_size"], config["seed"]) != (t, s, seed) or any(embedded[k] != config[k] for k in fields) or payload["source_checkpoint_sha256"] != checkpoint_hash:
            raise ValueError(f"Configuration mismatch: {case}")
        p = payload["patch"]
        if p.shape != (3, s, s) or not torch.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            raise ValueError(f"Invalid patch: {case}")
        if (config["top"], config["left"]) != (32-s, 32-s) or config["augmentation"] is not None:
            raise ValueError(f"Unexpected evaluation configuration: {case}")
        cases.append((item, config, val, path, p))
    if len({(x[0]["target"], x[0]["size"], x[0]["seed"]) for x in cases}) != len(cases):
        raise ValueError("Duplicate configurations")
    if sha256(args.archive) != ARCHIVE_HASH:
        raise ValueError("Official archive SHA-256 mismatch")
    with tarfile.open(args.archive, "r:gz") as archive:
        f = archive.extractfile("cifar-10-batches-py/test_batch")
        raw = f.read()
    if hashlib.md5(raw).hexdigest() != "40351d587109b95175f43aff81a1287e":
        raise ValueError("Official test batch MD5 mismatch")
    batch = pickle.loads(raw, encoding="latin1")
    images = torch.from_numpy(batch["data"].reshape(-1, 3, 32, 32).copy()).float().div_(255)
    labels = torch.tensor(batch["labels"], dtype=torch.long)
    if images.shape != (10000, 3, 32, 32) or torch.bincount(labels, minlength=10).tolist() != [1000]*10:
        raise ValueError("Unexpected official test batch")
    dataset = TensorDataset(images, labels)
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = VGG16BN().to(device)
    saved = load_checkpoint(checkpoint, model)
    if saved["config"]["dataset_source"] != "official_cifar10" or tuple(saved["config"]["class_names"]) != CLASS_NAMES or saved["config"]["split_sha256"] != plan["dataset_provenance"]["split_file_sha256"]:
        raise ValueError("Model provenance mismatch")
    model.eval().requires_grad_(False)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    first, conf, _, _, patch = cases[0]
    s = first["size"]
    loc = lambda n: fixed_placement(n, 32, s, top=conf["top"], left=conf["left"])
    x = images[:4]
    patched = apply_patch(x, patch, locations=loc(4))
    assert torch.equal(x[:, :, :32-s, :], patched[:, :, :32-s, :])
    assert torch.equal(patched[:, :, 32-s:, 32-s:], patch.expand(4, -1, -1, -1))
    smoke = collect_predictions(model, DataLoader(Subset(dataset, range(64)), batch_size=32), device=device, patch=patch, placement=loc)
    metric = targeted_asr(smoke, first["target"])
    assert metric.total == int(((smoke.labels == smoke.clean_predictions) & (smoke.labels != first["target"])).sum())
    assert metric.successes == int((((smoke.labels == smoke.clean_predictions) & (smoke.labels != first["target"])) & (smoke.patched_predictions == first["target"])).sum())
    print(f"Smoke passed: 64 images, success {metric.successes}/{metric.total}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)
    rows, comparisons, manifest, examples = [], [], [], {}
    for i, (item, conf, val, path, patch) in enumerate(cases, 1):
        t, s, seed = item["target"], item["size"], item["seed"]
        loc = lambda n, s=s, conf=conf: fixed_placement(n, 32, s, top=conf["top"], left=conf["left"])
        rec = collect_predictions(model, loader, device=device, patch=patch, placement=loc)
        clean, attack = clean_accuracy(rec), targeted_asr(rec, t)
        if len(rec) != 10000: raise ValueError("Incomplete test evaluation")
        pct = 100*attack.rate if attack.rate is not None else None
        row = dict(patch_size=s, target_class=t, target_name=CLASS_NAMES[t], seed=seed, classifier="VGG16BN", classifier_checkpoint=str(checkpoint), patch_checkpoint=str(path), top=conf["top"], left=conf["left"], clean_correct=clean.successes, total=clean.total, clean_accuracy_pct=100*clean.rate, eligible=attack.total, successes=attack.successes, targeted_asr_pct=pct)
        rows.append(row)
        vpct = 100*val["targeted_asr"] if val["targeted_asr"] is not None else None
        comparisons.append(dict(patch_size=s, target_class=t, seed=seed, validation_asr_pct=vpct, test_asr_pct=pct, difference_percentage_points=pct-vpct if pct is not None and vpct is not None else None, comparable=True, notes="Same patch, classifier, placement, unaugmented preprocessing and clean-correct non-target denominator; distinct validation and test images."))
        manifest.append(dict(config=item, patch_path=str(path), patch_sha256=val["patch_file_sha256"], validation_summary=str(path.parent / "summary.json"), top=conf["top"], left=conf["left"], optimization_steps=conf["steps"], optimization_batch_size=conf["batch_size"], learning_rate=conf["learning_rate"]))
        eligible = (rec.clean_predictions == rec.labels) & (rec.labels != t)
        for success in (True, False):
            if success not in examples:
                mask = eligible & ((rec.patched_predictions == t) == success)
                if mask.any():
                    ix = int(mask.nonzero()[0]); examples[success] = (ix, t, s, conf["top"], conf["left"], patch.clone(), int(rec.labels[ix]), int(rec.clean_predictions[ix]), int(rec.patched_predictions[ix]))
        print(f"Evaluated {i}/{len(cases)}: size={s} target={t} seed={seed}, {attack.successes}/{attack.total}", flush=True)
    if not all(torch.equal(v.cpu(), state[k]) for k, v in model.state_dict().items()): raise ValueError("Classifier state changed")
    write_csv(out / "results.csv", rows)
    write_csv(out / "validation_comparison.csv", comparisons)
    aggregates = []
    for s in SIZES:
        for t in range(10):
            values = [r["targeted_asr_pct"] for r in rows if r["patch_size"] == s and r["target_class"] == t and r["targeted_asr_pct"] is not None]
            aggregates.append(dict(patch_size=s, target_class=t, target_name=CLASS_NAMES[t], seeds=len(values), mean_asr_pct=statistics.mean(values) if values else None, sample_std_percentage_points=statistics.stdev(values) if len(values)>1 else None))
    summary = dict(classifier="VGG16BN", classifier_checkpoint=str(checkpoint), classifier_sha256=checkpoint_hash, dataset="Official CIFAR-10 test batch", samples=10000, clean_correct=rows[0]["clean_correct"], clean_accuracy_pct=rows[0]["clean_accuracy_pct"], sizes=list(SIZES), targets=list(range(10)), seeds=sorted({r["seed"] for r in rows}), evaluations=len(rows), per_configuration=aggregates, overall_mean_of_configuration_means_pct=statistics.mean(a["mean_asr_pct"] for a in aggregates if a["mean_asr_pct"] is not None))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    coverage = [dict(size=s,target=t,seed=seed) for s in SIZES for t in range(10) for seed in (42,43,44) if not any(r["patch_size"]==s and r["target_class"]==t and r["seed"]==seed for r in rows)]
    info = dict(git_commit="cbc0e430a3995821b57898e49c04949995d2fe88", classifier_sha256=checkpoint_hash, archive_sha256=ARCHIVE_HASH, test_batch_md5="40351d587109b95175f43aff81a1287e", dataset_split="official test_batch, in original order", samples=10000, cases=manifest, missing_configurations=coverage, evaluation_interfaces=["evaluation.evaluator.collect_predictions", "evaluation.metrics.clean_accuracy", "evaluation.metrics.targeted_asr", "evaluation.placement.fixed_placement", "attacks.patch.apply_patch"], preprocessing="CHW float32 / 255; model internal normalization; no augmentation", normalization_mean=[0.4914,0.4822,0.4465], normalization_std=[0.2023,0.1994,0.2010], device=str(device), torch=torch.__version__, torchvision=torchvision.__version__, numpy=np.__version__, smoke_samples=64, smoke_successes=metric.successes, smoke_eligible=metric.total, model_state_unchanged=True, ai_assistance="Codex assisted implementation and evaluation; human verification is pending.")
    (out / "evaluation_manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    matrix = np.array([[next(a["mean_asr_pct"] for a in aggregates if a["patch_size"]==s and a["target_class"]==t) for t in range(10)] for s in SIZES])
    fig, ax = plt.subplots(figsize=(10,4)); im=ax.imshow(matrix, vmin=0, vmax=100, cmap="viridis", aspect="auto"); ax.set_xticks(range(10), CLASS_NAMES, rotation=45, ha="right"); ax.set_yticks(range(4), [f"{s}x{s}" for s in SIZES]); ax.set_title("Mean targeted test ASR (%)"); fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(out/"targeted_asr_heatmap.png", dpi=300); plt.close(fig)
    means=matrix.mean(axis=1); stds=matrix.std(axis=1, ddof=1)
    fig, ax=plt.subplots(); ax.errorbar(SIZES, means, yerr=stds, marker="o", capsize=4); ax.set_xticks(SIZES); ax.set_xlabel("Patch side (pixels)"); ax.set_ylabel("Targeted ASR (%)"); ax.set_title("Mean across classes; error bars: sample SD across 10 class means"); fig.tight_layout(); fig.savefig(out/"targeted_asr_vs_patch_size.png", dpi=300); plt.close(fig)
    fig, ax=plt.subplots(); ax.scatter([c["validation_asr_pct"] for c in comparisons], [c["test_asr_pct"] for c in comparisons], alpha=.7); ax.plot([0,100],[0,100], "k--"); ax.set(xlabel="Validation ASR (%)", ylabel="Test ASR (%)", xlim=(0,100), ylim=(0,100), title="Matched patch configurations"); fig.tight_layout(); fig.savefig(out/"validation_vs_test.png", dpi=300); plt.close(fig)
    if len(examples)==2:
        fig, axes=plt.subplots(2,2,figsize=(7,7))
        for rowindex, success in enumerate((True,False)):
            ix,t,s,top,left,p,truth,clean,pred=examples[success]; xp=apply_patch(images[ix:ix+1],p,locations=fixed_placement(1,32,s,top=top,left=left))[0]
            for ax, image, title in ((axes[rowindex,0],images[ix],"Original"),(axes[rowindex,1],xp,"Patched")):
                ax.imshow(image.permute(1,2,0)); ax.axis("off"); ax.set_title(title)
            axes[rowindex,0].set_ylabel("")
            axes[rowindex,0].set_title(f"{'Success' if success else 'Failure'}: true {CLASS_NAMES[truth]}, clean {CLASS_NAMES[clean]}")
            axes[rowindex,1].set_title(f"target {CLASS_NAMES[t]}, patched {CLASS_NAMES[pred]}\nsize {s}, test index {ix}")
        fig.tight_layout(); fig.savefig(out/"targeted_attack_examples.png",dpi=300); plt.close(fig)
    differences=[c["difference_percentage_points"] for c in comparisons if c["difference_percentage_points"] is not None]
    best=max(aggregates,key=lambda a:a["mean_asr_pct"]); worst=min(aggregates,key=lambda a:a["mean_asr_pct"])
    repeat=[a for a in aggregates if a["seeds"]>1]
    text = "# VGG targeted final test\n\n" + f"Official test: {rows[0]['clean_correct']}/10000 clean correct ({rows[0]['clean_accuracy_pct']:.2f}%). Evaluated {len(rows)} patches, with no optimization on test data.\n\n" + "Mean ASR across the ten target-class means by size: " + ", ".join(f"{s}x{s}: {m:.2f}% (class sample SD {sd:.2f} pp)" for s,m,sd in zip(SIZES,means,stds)) + ".\n\n" + f"Highest class/size mean: {best['target_name']} {best['patch_size']}x{best['patch_size']} ({best['mean_asr_pct']:.2f}%); lowest: {worst['target_name']} {worst['patch_size']}x{worst['patch_size']} ({worst['mean_asr_pct']:.2f}%). Larger patches cover more pixels, which may increase attack capacity, but these observations do not establish causation.\n\n" + "Repeated seed results: " + "; ".join(f"{a['target_name']} {a['patch_size']}x{a['patch_size']}: {a['mean_asr_pct']:.2f}% mean, {a['sample_std_percentage_points']:.2f} pp sample SD (n={a['seeds']})" for a in repeat) + ". Other configurations have one seed and no estimable seed SD.\n\n" + f"Matched test minus validation ASR averages {statistics.mean(differences):+.2f} pp across {len(differences)} configurations; range {min(differences):+.2f} to {max(differences):+.2f} pp. Both splits are independent and use the same eligible-image definition.\n\n" + "Examples show the first eligible success and failure in the fixed predeclared case order; they are illustrative, not representative frequencies. Digital fixed-corner evaluation on one classifier and incomplete seed coverage limit generalization. The seed-averaged class plot uses sample SD across class means, not uncertainty across seeds.\n\nAI assistance: Codex generated the evaluation script and analysis; human verification is pending.\n"
    (out / "final_test_summary.md").write_text(text,encoding="utf-8")
    print("Completed", flush=True)


if __name__ == "__main__":
    main()
