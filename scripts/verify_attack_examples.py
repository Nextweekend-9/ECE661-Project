"""Recheck only the previously displayed white-box examples on the original models."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import pickle
from pathlib import Path
import tarfile

import numpy as np
import torch
import torchvision
from attacks.patch import apply_patch
from datasets.official_cifar10 import CLASS_NAMES
from evaluation.placement import fixed_placement
from models import VGG16BN
from training.vgg import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "data/cifar10-official/cifar-10-python.tar.gz"
ARCHIVE_SHA = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
TEST_MD5 = "40351d587109b95175f43aff81a1287e"
SPECS = {
    "resnet_untargeted": {"figure":"final_results/resnet/untargeted/untargeted_attack_examples.png", "result":"final_results/resnet/untargeted/results.csv", "manifest":"final_results/resnet/untargeted/evaluation_manifest.json", "patch":"artifacts/resnet-untargeted/size-7.pt", "patch_key":"learned_patch", "classifier":"ResNet-18", "size":7,"seed":42,"target":None,"indices":[25,0],"expected_true":[2,3],"expected_clean":[2,3],"expected_patched":[3,3],"expected_success":[True,False]},
    "resnet_targeted": {"figure":"final_results/resnet/targeted/targeted_attack_examples.png", "result":"final_results/resnet/targeted/results.csv", "manifest":"final_results/resnet/targeted/evaluation_manifest.json", "patch":"artifacts/resnet-targeted/target-0-size-7.pt", "patch_key":"learned_patch", "classifier":"ResNet-18", "size":7,"seed":42,"target":0,"indices":[25,0],"expected_true":[2,3],"expected_clean":[2,3],"expected_patched":[0,3],"expected_success":[True,False]},
    "vgg_targeted": {"figure":"final_results/vgg/targeted/targeted_attack_examples.png", "result":"final_results/vgg/targeted/results.csv", "manifest":"final_results/vgg/targeted/evaluation_manifest.json", "patch":"results/official-cifar10-seed42-20261105/targeted/target_0_size_3_seed_42/patch.pt", "patch_key":"patch", "classifier":"VGG16-BN", "size":3,"seed":42,"target":0,"indices":[342,0],"expected_true":[2,3],"expected_clean":[2,3],"expected_patched":[0,3],"expected_success":[True,False]},
}


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def test_batch(root=ROOT):
    archive=root/ARCHIVE
    if sha(archive)!=ARCHIVE_SHA:raise ValueError("Official archive hash mismatch")
    with tarfile.open(archive,"r:gz") as tar:raw=tar.extractfile("cifar-10-batches-py/test_batch").read()
    if hashlib.md5(raw).hexdigest()!=TEST_MD5:raise ValueError("Official test batch hash mismatch")
    data=pickle.loads(raw,encoding="latin1")
    images=data["data"].reshape(-1,3,32,32)
    if images.shape!=(10000,3,32,32) or len(data["labels"])!=10000:raise ValueError("Unexpected official test data")
    return images,data["labels"]


def validated_patch(spec,root=ROOT):
    path=root/spec["patch"]
    with (root/spec["result"]).open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    row=next(r for r in rows if int(r["patch_size"])==spec["size"] and int(r["seed"])==spec["seed"] and (spec["target"] is None or int(r["target_class"])==spec["target"]))
    manifest=json.loads((root/spec["manifest"]).read_text(encoding="utf-8"))
    if spec["classifier"]=="ResNet-18":expected=row["patch_sha256"]
    else:
        case=next(x for x in manifest["cases"] if (x["config"]["target"],x["config"]["size"],x["config"]["seed"])==(spec["target"],spec["size"],spec["seed"]))
        expected=case["patch_sha256"]
    actual=sha(path)
    if actual!=expected:raise ValueError(f"Patch hash mismatch: {spec['patch']}")
    payload=torch.load(path,map_location="cpu",weights_only=True)
    patch=payload[spec["patch_key"]]
    if tuple(patch.shape)!=(3,spec["size"],spec["size"]) or not torch.isfinite(patch).all() or patch.min()<0 or patch.max()>1:raise ValueError("Invalid patch tensor")
    checkpoint_hash=manifest["classifier_sha256"]
    embedded=payload.get("checkpoint_sha256",payload.get("source_checkpoint_sha256"))
    if embedded!=checkpoint_hash:raise ValueError("Patch classifier identity mismatch")
    return patch,actual,checkpoint_hash,manifest


def classify_samples(model,device,images,labels,patch,spec):
    ids=spec["indices"]
    sample=torch.from_numpy(images[ids].copy()).float().div_(255).to(device)
    location=fixed_placement(len(ids),32,spec["size"],top=32-spec["size"],left=32-spec["size"]).to(device)
    patched=apply_patch(sample,patch.to(device),locations=location)
    s=spec["size"]
    if not torch.equal(sample[:,:,:32-s,:],patched[:,:,:32-s,:]) or not torch.equal(sample[:,:,32-s:,:32-s],patched[:,:,32-s:,:32-s]):raise ValueError("Pixels outside patch changed")
    model.eval().requires_grad_(False)
    with torch.inference_mode():
        clean_logits=model(sample).cpu()
        patched_logits=model(patched).cpu()
    output=[]
    for j,index in enumerate(ids):
        truth=int(labels[index]);clean=int(clean_logits[j].argmax());pred=int(patched_logits[j].argmax())
        success=(pred!=truth) if spec["target"] is None else (pred==spec["target"])
        eligible=clean==truth and (spec["target"] is None or truth!=spec["target"])
        matches=(truth==spec["expected_true"][j] and clean==spec["expected_clean"][j] and pred==spec["expected_patched"][j] and success==spec["expected_success"][j] and eligible)
        output.append({"test_index":index,"ground_truth":truth,"clean_prediction":clean,"patched_prediction":pred,"target_class":spec["target"],"eligible":bool(eligible),"success":bool(success),"matches_original_figure":bool(matches),"clean_logits":clean_logits[j].tolist(),"patched_logits":patched_logits[j].tolist(),"source_rgb_sha256":hashlib.sha256(images[index].tobytes()).hexdigest(),"patched_float32_chw_sha256":hashlib.sha256(patched[j].cpu().contiguous().numpy().tobytes()).hexdigest()})
    return output


def verify(root=ROOT,device="cpu",resnet_checkpoint=None):
    images,labels=test_batch(root);records=[]
    for name,spec in SPECS.items():
        patch,patch_sha,checkpoint_sha,manifest=validated_patch(spec,root)
        case={"experiment":name,"original_figure":spec["figure"],"original_figure_sha256":sha(root/spec["figure"]),"classifier":spec["classifier"],"checkpoint_expected_sha256":checkpoint_sha,"checkpoint_path":None,"checkpoint_actual_sha256":None,"patch_checkpoint":spec["patch"],"patch_sha256":patch_sha,"patch_size":spec["size"],"patch_seed":spec["seed"],"target_class":spec["target"],"placement_top_left":[32-spec["size"],32-spec["size"]],"samples":[],"status":"NOT VERIFIED"}
        checkpoint=(root/"results/official-cifar10-seed42-20261105/training/best.pt") if spec["classifier"]=="VGG16-BN" else (Path(resnet_checkpoint) if resnet_checkpoint else None)
        if checkpoint is None or not checkpoint.exists():
            case["missing"]="Original ResNet-18 classifier checkpoint with the recorded SHA-256 was not found locally." if spec["classifier"]=="ResNet-18" else "Original VGG classifier checkpoint is missing."
            records.append(case);continue
        actual=sha(checkpoint);case["checkpoint_actual_sha256"]=actual
        if actual!=checkpoint_sha:raise ValueError(f"Checkpoint SHA-256 mismatch for {name}")
        try:case["checkpoint_path"]=checkpoint.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:case["checkpoint_path"]=checkpoint.name
        if spec["classifier"]=="VGG16-BN":
            model=VGG16BN();saved=load_checkpoint(checkpoint,model)
            if saved["config"]["dataset_source"]!="official_cifar10" or tuple(saved["config"]["class_names"])!=CLASS_NAMES:raise ValueError("VGG checkpoint provenance mismatch")
        else:
            from models.resnet import CIFARResNet18
            from scripts.run_untargeted_patch import load_victim_checkpoint
            model=CIFARResNet18()
            provenance=json.loads((root/"data/cifar10-official/provenance.json").read_text(encoding="utf-8"))
            load_victim_checkpoint(checkpoint,model,provenance)
        model.to(device)
        case["samples"]=classify_samples(model,torch.device(device),images,labels,patch,spec)
        case["status"]="PASS" if all(r["matches_original_figure"] for r in case["samples"]) else "FAIL"
        records.append(case)
    return {"dataset":{"split":"official CIFAR-10 test batch in original order","archive_path":ARCHIVE,"archive_sha256":ARCHIVE_SHA,"test_batch_md5":TEST_MD5,"preprocessing":"CHW uint8 converted to float32 divided by 255; model internal normalization; no augmentation","placement":"fixed bottom-right, applied before model normalization"},"cases":records,"distinct_images_inferred":len({r["test_index"] for c in records for r in c["samples"]}),"sample_patch_evaluations":sum(len(c["samples"]) for c in records),"device":str(device),"torch":str(torch.__version__),"torchvision":str(torchvision.__version__),"ai_assistance":"Codex executed the requested sample-only verification; model outputs and human review are recorded separately."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cpu",choices=("cpu","cuda","mps"))
    parser.add_argument("--resnet-checkpoint")
    parser.add_argument("--output",default="final_results/audit/attack_examples_verification.json")
    args=parser.parse_args()
    output=Path(args.output);output=output if output.is_absolute() else ROOT/output
    if output.exists():raise FileExistsError("Refusing to overwrite previous verification evidence")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    result=verify(device=args.device,resnet_checkpoint=args.resnet_checkpoint)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({"cases":{x["experiment"]:x["status"] for x in result["cases"]},"distinct_images_inferred":result["distinct_images_inferred"],"sample_patch_evaluations":result["sample_patch_evaluations"]}))


if __name__=="__main__":main()
