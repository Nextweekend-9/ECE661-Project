"""Render Figure 10 from previously verified examples without model inference."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from attacks.patch import apply_patch
from evaluation.placement import fixed_placement
from scripts.verify_attack_examples import ROOT, SPECS, CLASS_NAMES, test_batch, validated_patch, sha
from scripts import plot_publication_figures as publication

EVIDENCE = "final_results/audit/attack_examples_verification.json"
NAME = "figure_10_patch_examples"
CAPTION = ("Verified original VGG16-BN targeted examples on the official CIFAR-10 test set: "
           "index 342 is the original successful example and index 0 is the original failed example. "
           "Both use the seed-42 3x3 patch at the bottom-right corner, with airplane as the target. "
           "Original images and patch pixel values are unchanged. ResNet examples are excluded because "
           "their original classifier checkpoint is unavailable. These examples are illustrative, not representative frequencies.")


def verified_visual_data(root=ROOT,evidence_path=None):
    evidence_path=evidence_path or root/EVIDENCE
    record=json.loads(evidence_path.read_text(encoding="utf-8"))
    images,labels=test_batch(root)
    output=[]
    for case in record["cases"]:
        if case["status"]!="PASS":continue
        spec=SPECS[case["experiment"]]
        if case["original_figure_sha256"]!=sha(root/spec["figure"]):raise ValueError("Original figure hash mismatch")
        patch,patch_hash,checkpoint_hash,_=validated_patch(spec,root)
        if patch_hash!=case["patch_sha256"] or checkpoint_hash!=case["checkpoint_expected_sha256"] or case["checkpoint_actual_sha256"]!=checkpoint_hash:raise ValueError("Evidence provenance mismatch")
        checkpoint=case["checkpoint_path"]
        if not checkpoint or not (root/checkpoint).is_file() or sha(root/checkpoint)!=checkpoint_hash:raise ValueError("Verified checkpoint unavailable or changed")
        if [r["test_index"] for r in case["samples"]]!=spec["indices"]:raise ValueError("Example indices changed")
        for i,item in enumerate(case["samples"]):
            index=item["test_index"]
            if (int(labels[index])!=item["ground_truth"] or item["ground_truth"]!=spec["expected_true"][i] or item["clean_prediction"]!=spec["expected_clean"][i] or item["patched_prediction"]!=spec["expected_patched"][i] or item["success"]!=spec["expected_success"][i] or item["target_class"]!=spec["target"] or not item["eligible"] or not item["matches_original_figure"]):raise ValueError("Example evidence does not match the original figure")
            if int(np.argmax(item["clean_logits"]))!=item["clean_prediction"] or int(np.argmax(item["patched_logits"]))!=item["patched_prediction"]:raise ValueError("Logits do not match the recorded predictions")
            if hashlib.sha256(images[index].tobytes()).hexdigest()!=item["source_rgb_sha256"]:raise ValueError("Original image hash mismatch")
            original=torch.from_numpy(images[index].copy()).float().div_(255).unsqueeze(0)
            pos=32-spec["size"]
            patched=apply_patch(original,patch,locations=fixed_placement(1,32,spec["size"],top=pos,left=pos))
            if hashlib.sha256(patched[0].contiguous().numpy().tobytes()).hexdigest()!=item["patched_float32_chw_sha256"]:raise ValueError("Patched image hash mismatch")
            output.append({"experiment":case["experiment"],"item":item,"size":spec["size"],"original":original[0].permute(1,2,0).numpy(),"patch":patch.permute(1,2,0).numpy(),"patched":patched[0].permute(1,2,0).numpy()})
    if len(output)<2:raise ValueError("Not enough verified original examples for Figure 10")
    return output,record


def render_figure(rows):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.titlesize":8,"figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white","pdf.fonttype":42,"ps.fonttype":42})
    fig,axes=plt.subplots(len(rows),3,figsize=(7.4,3.2*len(rows)),squeeze=False)
    for row,axes_row in zip(rows,axes):
        item=row["item"];truth=CLASS_NAMES[item["ground_truth"]];clean=CLASS_NAMES[item["clean_prediction"]];pred=CLASS_NAMES[item["patched_prediction"]]
        target="Untargeted" if item["target_class"] is None else f"Target: {CLASS_NAMES[item['target_class']]}"
        label="Success" if item["success"] else "Failure"
        titles=(f"Original (test index {item['test_index']})\nTrue: {truth}; clean: {clean}",f"{row['size']}x{row['size']} patch\n{target}",f"Patched: {pred}\n{label}")
        for ax,pixels,title in zip(axes_row,(row["original"],row["patch"],row["patched"]),titles):
            ax.imshow(pixels,interpolation="nearest",vmin=0,vmax=1);ax.set_title(title);ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():spine.set_visible(False)
    fig.suptitle("Verified VGG16-BN targeted examples",fontsize=10)
    fig.subplots_adjust(left=.04,right=.96,bottom=.04,top=.91,wspace=.18,hspace=.55)
    return fig


def build(output=ROOT/"final_results/publication_figures",root=ROOT,evidence_path=None):
    output=Path(output);output=output if output.is_absolute() else root/output
    if not (output/"figure_manifest.json").exists() or not (output/"human_visual_review.json").exists():raise ValueError("Existing publication manifest and review ledger are required")
    ledger=json.loads((output/"human_visual_review.json").read_text(encoding="utf-8"))
    reviewed=ledger.get("reviewed_output_sha256",{})
    reviewed_files={f"{NAME}.{ext}" for ext in ("png","pdf")}
    if reviewed_files & set(reviewed):
        if not reviewed_files.issubset(reviewed) or ledger.get("figure_10_review",{}).get("status")!="COMPLETED":raise ValueError("Incomplete Figure 10 visual review")
        if evidence_path is not None and Path(evidence_path).resolve()!=(root/EVIDENCE).resolve():raise ValueError("Cannot change evidence for a reviewed figure")
        if any(not (output/name).is_file() or sha(output/name)!=reviewed[name] for name in reviewed_files):raise ValueError("Reviewed Figure 10 output changed")
        manifest=publication.build(output,root)
        return next(entry for entry in manifest["figures"] if entry["id"]==NAME)
    rows,evidence=verified_visual_data(root,evidence_path)
    # This invocation is limited to the verified VGG pair, as documented in its caption.
    if {r["experiment"] for r in rows}!={"vgg_targeted"}:raise ValueError("Figure 10 caption must be updated before adding more experiments")
    manifest_path=output/"figure_manifest.json";manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    previous=next((entry for entry in manifest["figures"] if entry["id"]==NAME),None)
    for suffix in ("png","pdf"):
        path=output/f"{NAME}.{suffix}"
        if path.exists() and (not previous or previous["output_sha256"].get(path.name)!=sha(path)):
            raise FileExistsError("Refusing to overwrite an unrecognized or modified Figure 10")
    fig=render_figure(rows)
    png=output/f"{NAME}.png";pdf=output/f"{NAME}.pdf"
    fig.savefig(png,dpi=300);fig.savefig(pdf,metadata={"Creator":"ECE661 verified example figure","CreationDate":None,"ModDate":None});plt.close(fig)
    inputs=[EVIDENCE,"final_results/vgg/targeted/targeted_attack_examples.png","final_results/vgg/targeted/evaluation_manifest.json",SPECS["vgg_targeted"]["patch"],"results/official-cifar10-seed42-20261105/training/best.pt","data/cifar10-official/cifar-10-python.tar.gz"]
    entry={"id":NAME,"files":[png.name,pdf.name],"input_sha256":{name:sha(root/name) for name in inputs},"output_sha256":{png.name:sha(png),pdf.name:sha(pdf)},"aggregation":"None; the same previously displayed success and failure are shown.","units":"CIFAR-10 RGB pixel values, unchanged", "uncertainty":"No statistical uncertainty shown", "verification":"Sample-only original-model inference and input hashes verified for VGG; visual review pending for this new Figure 10.","human_visual_review":{"status":"PENDING"},"caption":CAPTION,"example_indices":[r["item"]["test_index"] for r in rows],"coverage":["VGG16-BN targeted"],"excluded":["ResNet-18 untargeted: original checkpoint unavailable","ResNet-18 targeted: original checkpoint unavailable"]}
    manifest["figures"]=[f for f in manifest["figures"] if f["id"]!=NAME]+[entry]
    manifest["skipped"]=[s for s in manifest["skipped"] if s["id"]!=NAME]
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    publication.build(output,root)
    return entry


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",default="final_results/publication_figures");args=parser.parse_args();entry=build(args.output);print(f"Wrote {', '.join(entry['files'])} using the original VGG pair.")


if __name__=="__main__":main()
