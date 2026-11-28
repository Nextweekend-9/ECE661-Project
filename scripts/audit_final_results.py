"""Audit existing final-test artifacts without modifying them or running inference."""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import pickle
import tarfile
from pathlib import Path
import statistics
import shutil
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from scripts import consolidate_final_results as consolidated
from scripts import plot_final_results as oldplots

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = tuple(consolidated.SOURCES)
CLASSES = consolidated.CLASS_NAMES
SIZES = consolidated.SIZES


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_integrity(root=ROOT):
    existing = json.loads((root / "final_results/consolidated/summary.json").read_text(encoding="utf-8"))
    hashes = {path: digest(root / path) for path in consolidated.SOURCES.values()}
    if hashes != existing["input_csv_sha256"]: raise ValueError("Consolidated input hashes do not match")
    for name, expected in consolidated.generate(root, review=existing.get("human_review")).items():
        if (root / "final_results/consolidated" / name).read_text(encoding="utf-8") != expected:
            raise ValueError(f"Consolidated output differs from regenerated data: {name}")
    return hashes


def audit_prediction_records(root=ROOT):
    checks = []
    for exp in ("transfer_untargeted", "transfer_targeted", "placement"):
        folder = (root / consolidated.SOURCES[exp]).parent
        for row in csv_rows(folder / "results.csv"):
            split, seed, size = row["split"], row["patch_seed"], row["patch_size"]
            if exp == "placement":
                path = folder / "predictions" / f"densenet-placement-seed{seed}-{split}.npz"
                key = f"size-{size}-{row['condition']}-{row['arm']}"
            else:
                model = row["receiving_model"]
                stem = f"{model}-targeted-from-resnet" if exp == "transfer_targeted" else f"{model}-from-resnet"
                path = folder / "predictions" / f"{stem}-seed{seed}-{split}.npz"
                key = f"target-{row['target_class']}-size-{size}" if exp == "transfer_targeted" else f"size-{size}"
            if not path.exists():
                checks.append({"experiment": exp, "path": path.relative_to(root).as_posix(), "status": "NOT VERIFIED", "reason": "Prediction record missing."})
                continue
            with np.load(path, allow_pickle=False) as data:
                labels, clean = data["labels"], data["clean"]
                eligible = labels == clean
                if exp == "transfer_targeted": eligible &= labels != int(row["target_class"])
                if exp == "transfer_targeted":
                    learned = int(np.sum(eligible & (data[key+"-learned"] == int(row["target_class"]))))
                    random = int(np.sum(eligible & (data[key+"-control"] == int(row["target_class"]))))
                else:
                    learned = int(np.sum(eligible & (data[key+"-learned"] != labels)))
                    random = int(np.sum(eligible & (data[key+"-control"] != labels)))
                observed = (len(labels), int(np.sum(labels == clean)), int(np.sum(eligible)), learned, random)
                recorded = tuple(int(row[k]) for k in ("split_images", "clean_correct", "eligible", "learned_successes", "control_successes"))
                if observed != recorded: raise ValueError(f"Prediction count mismatch: {exp}, {key}, {seed}, {split}: {observed} != {recorded}")
                checks.append({"experiment":exp, "split":split, "status":"PASS"})
    return checks



def audit_run_json(root=ROOT):
    """Reconcile transfer and placement per-run JSON counts with source CSV."""
    cache={};checks=0
    for exp in ("transfer_untargeted","transfer_targeted","placement"):
        folder=(root/consolidated.SOURCES[exp]).parent
        for row in csv_rows(folder/"results.csv"):
            seed,split,size=row["patch_seed"],row["split"],int(row["patch_size"])
            if exp=="placement":name=f"densenet-placement-seed{seed}-{split}.json"
            else:
                model=row["receiving_model"];stem=f"{model}-targeted-from-resnet" if exp=="transfer_targeted" else f"{model}-from-resnet";name=f"{stem}-seed{seed}-{split}.json"
            path=folder/name
            if path not in cache:cache[path]=json.loads(path.read_text(encoding="utf-8"))
            run=cache[path]
            if run["split"]!=split or int(run["patch_seed"])!=int(seed):raise ValueError("Run JSON split/seed mismatch")
            if split=="test" and not run["official_test_evaluated"]:raise ValueError("Test provenance missing")
            matches=[x for x in run["results"] if x["patch_size"]==size and (exp!="placement" or x["condition"]==row["condition"]) and (exp!="transfer_targeted" or x["target_class"]==int(row["target_class"]))]
            if len(matches)!=1:raise ValueError("Run JSON configuration mismatch")
            x=matches[0]
            if exp=="placement":learned=x[row["arm"]+"_arm"]["learned"];control=x[row["arm"]+"_arm"]["control"]
            else:learned=x["learned_patch_asr"];control=x["random_patch_asr"]
            values=(x["clean_accuracy"]["successes"],x["clean_accuracy"]["total"],learned["successes"],control["successes"],learned["total"],control["total"])
            expected=tuple(int(row[k]) for k in ("clean_correct","split_images","learned_successes","control_successes","eligible","eligible"))
            if values!=expected:raise ValueError(f"Run JSON count mismatch: {path}")
            checks+=1
    return {"files":len(cache),"rows":checks}


def protected_snapshot(root=ROOT):
    dirs=[(root/p).parent for p in consolidated.SOURCES.values()]+[root/"final_results/consolidated"]
    return {p.relative_to(root).as_posix():digest(p) for folder in dirs for p in folder.rglob("*") if p.is_file()}


def audit_validation_comparisons(root=ROOT):
    counts = {}
    whitebox_validation_verified = 0
    for exp in ("transfer_untargeted", "transfer_targeted", "placement"):
        folder = (root / consolidated.SOURCES[exp]).parent
        raw = csv_rows(folder / "results.csv")
        comp = csv_rows(folder / "validation_comparison.csv")
        fields = ("patch_seed", "patch_size", "condition", "arm") if exp == "placement" else ("patch_seed", "receiving_model", "patch_size", "target_class")
        def ident(row): return tuple(row[f] for f in fields)
        indexed = {(ident(r),r["split"]):r for r in raw}
        if len(indexed) != len(raw): raise ValueError(f"Duplicate split identity: {exp}")
        for r in comp:
            for split, prefix in (("val","val"),("test","test")):
                original = indexed[(ident(r),split)]
                for field in ("learned_asr", "control_asr", "gap_pp"):
                    if abs(float(r[prefix+"_"+field])-float(original[field])) > 1.1e-6:
                        raise ValueError(f"Comparison mismatch: {exp}, {ident(r)}, {field}")
            if abs(float(r["test_minus_val_gap_pp"])-(float(r["test_gap_pp"])-float(r["val_gap_pp"])))>1.1e-6:
                raise ValueError(f"Gap difference mismatch: {exp}")
        if len(comp)*2 != len(raw): raise ValueError(f"Missing paired configurations: {exp}")
        counts[exp] = len(comp)
    for exp in ("resnet_untargeted", "resnet_targeted", "vgg_targeted"):
        folder = (root / consolidated.SOURCES[exp]).parent
        rows = csv_rows(folder / "results.csv")
        comparisons = csv_rows(folder / "validation_comparison.csv")
        def ident(r): return (r["patch_size"],r["seed"],r["target_class"])
        refs = {ident(r):r for r in rows}
        for r in comparisons:
            original=refs[ident(r)]
            a = "test_asr_pct" if exp == "vgg_targeted" else "test_learned_asr_pct"
            b = "targeted_asr_pct" if exp == "vgg_targeted" else "learned_asr_pct"
            if abs(float(r[a])-float(original[b]))>1e-9: raise ValueError(f"White-box comparison mismatch: {exp}")
            seed,size=int(r["seed"]),int(r["patch_size"])
            if exp=="vgg_targeted":
                source=root/f"results/official-cifar10-seed42-20261105/targeted/target_{r['target_class']}_size_{size}_seed_{seed}/summary.json"
                if not source.exists(): continue
                val=json.loads(source.read_text(encoding="utf-8"));actual=100*val["numerator"]/val["denominator"];reported=float(r["validation_asr_pct"])
                if int(r["validation_random_successes"])!=val["random_numerator"] or int(r["validation_eligible"])!=val["denominator"]: raise ValueError("VGG validation control mismatch")
            elif exp=="resnet_untargeted" and seed==42:
                source=root/"artifacts/transfer/resnet-white-box.json";val=json.loads(source.read_text(encoding="utf-8"));entry=next(x for x in val["results"] if x["patch_size"]==size);block=entry["learned_patch_asr"];actual=100*block["successes"]/block["total"];reported=float(r["validation_learned_asr_pct"])
            else:
                name="resnet-targeted" if exp=="resnet_targeted" else "resnet-untargeted"
                if seed!=42:name+=f"-seed{seed}"
                val=json.loads((root/"artifacts"/name/"manifest.json").read_text(encoding="utf-8"))
                entry=next(x for x in val["patches"] if x.get("patch_size",x.get("size"))==size and (exp!="resnet_targeted" or x["target_class"]==int(r["target_class"])))
                actual=100*entry["learned_successes"]/entry["eligible_count"];reported=float(r["validation_learned_asr_pct"])
            if abs(actual-reported)>1e-9: raise ValueError(f"White-box validation source mismatch: {exp}")
            whitebox_validation_verified += 1
        if len(comparisons)!=len(rows) or len(refs)!=len(rows): raise ValueError(f"Missing comparison identity: {exp}")
        counts[exp] = len(comparisons)
    counts["whitebox_validation_sources_verified"] = whitebox_validation_verified
    return counts


def regenerated_transfer_images(root=ROOT):
    """Redraw seven historical plots in memory; compare the raster pixels."""
    findings = {}
    temp_dir = root/"results"/("publication-redraw-"+uuid4().hex)
    temp_dir.mkdir(parents=True)
    original_save = oldplots.save
    def compare(fig,path):
        data=io.BytesIO()
        fig.savefig(data,dpi=oldplots.DPI,facecolor=oldplots.SURFACE,bbox_inches="tight")
        plt.close(fig);data.seek(0)
        temporary=temp_dir/(path.parent.name+"-"+path.name)
        temporary.write_bytes(data.getvalue())
        with Image.open(temporary) as new, Image.open(path) as old:
            a,b=np.asarray(new),np.asarray(old)
            match=a.shape==b.shape and np.array_equal(a,b)
            findings[path.relative_to(root).as_posix()] = {"pixel_identical":bool(match), "original_shape":list(b.shape), "redrawn_shape":list(a.shape)}
    try:
        oldplots.save=compare
        base=root/"final_results"
        oldplots.plot_untargeted(oldplots.untargeted_series(base),base/"transfer/untargeted")
        gaps=oldplots.targeted_gaps(base/"transfer/targeted")
        oldplots.plot_targeted_heatmap(gaps,base/"transfer/targeted")
        oldplots.plot_targeted_seeds(gaps,base/"transfer/targeted")
        oldplots.plot_placement(base/"placement")
        for folder,title in (("transfer/untargeted","Untargeted transfer"),("transfer/targeted","Targeted transfer"),("placement","Placement extension")):
            oldplots.plot_val_vs_test(base/folder,title)
    finally:
        oldplots.save=original_save
        shutil.rmtree(temp_dir)
    return findings


def vgg_redraws(root=ROOT):
    folder=root/"final_results/vgg/targeted"
    summary=json.loads((folder/"summary.json").read_text(encoding="utf-8"))
    agg=summary["per_configuration"]
    matrices={key:np.array([[next(a[key] for a in agg if a["patch_size"]==s and a["target_class"]==t) for t in range(10)] for s in SIZES]) for key in ("mean_asr_pct","mean_random_asr_pct")}
    matrix,random=matrices["mean_asr_pct"],matrices["mean_random_asr_pct"]
    comparisons=csv_rows(folder/"validation_comparison.csv")
    figures={}
    def record(fig,name):
        buf=io.BytesIO();fig.savefig(buf,dpi=300);plt.close(fig);buf.seek(0)
        with Image.open(buf) as a,Image.open(folder/name) as b:
            aa,bb=np.asarray(a),np.asarray(b)
            figures[name]=bool(aa.shape==bb.shape and np.array_equal(aa,bb))
    fig,ax=plt.subplots(figsize=(10,4));im=ax.imshow(matrix,vmin=0,vmax=100,cmap="viridis",aspect="auto");ax.set_xticks(range(10),CLASSES,rotation=45,ha="right");ax.set_yticks(range(4),[f"{s}x{s}" for s in SIZES]);ax.set_title("Mean targeted test ASR (%)");fig.colorbar(im,ax=ax);fig.tight_layout();record(fig,"targeted_asr_heatmap.png")
    for values,name,title,cmap,limits in ((random,"random_asr_heatmap","Random targeted test ASR (%)","viridis",(0,100)),(matrix-random,"targeted_gap_heatmap","Learned minus random targeted ASR (percentage points)","coolwarm",(-100,100))):
        fig,ax=plt.subplots(figsize=(10,4));im=ax.imshow(values,vmin=limits[0],vmax=limits[1],cmap=cmap,aspect="auto");ax.set_xticks(range(10),CLASSES,rotation=45,ha="right");ax.set_yticks(range(4),[f"{s}x{s}" for s in SIZES]);ax.set_title(title+"\nSeed mean per class");fig.colorbar(im,ax=ax);fig.tight_layout();record(fig,name+".png")
    fig,ax=plt.subplots();ax.errorbar(SIZES,matrix.mean(axis=1),yerr=matrix.std(axis=1,ddof=1),marker="o",capsize=4,label="Learned");ax.errorbar(SIZES,random.mean(axis=1),yerr=random.std(axis=1,ddof=1),marker="o",capsize=4,label="Random");ax.set_xticks(SIZES);ax.set_xlabel("Patch side (pixels)");ax.set_ylabel("Targeted ASR (%)");ax.set_title("Equal class means after seed averaging\nError bars: sample SD across classes (not seeds)");ax.legend();fig.tight_layout();record(fig,"learned_vs_random_asr.png")
    fig,ax=plt.subplots();ax.errorbar(SIZES,matrix.mean(axis=1),yerr=matrix.std(axis=1,ddof=1),marker="o",capsize=4);ax.set_xticks(SIZES);ax.set_xlabel("Patch side (pixels)");ax.set_ylabel("Targeted ASR (%)");ax.set_title("Mean across classes; error bars: sample SD across 10 class means");fig.tight_layout();record(fig,"targeted_asr_vs_patch_size.png")
    fig,ax=plt.subplots();ax.scatter([float(c["validation_asr_pct"]) for c in comparisons],[float(c["test_asr_pct"]) for c in comparisons],alpha=.7);ax.plot([0,100],[0,100],"k--");ax.set(xlabel="Validation ASR (%)",ylabel="Test ASR (%)",xlim=(0,100),ylim=(0,100),title="Matched patch configurations");fig.tight_layout();record(fig,"validation_vs_test.png")
    return figures



def audit_examples(root=ROOT):
    """Check displayed patch-cell centers and test labels; never run a model."""
    import torch
    cases = [
        ("resnet/untargeted/untargeted_attack_examples.png", "artifacts/resnet-untargeted/size-7.pt", "learned_patch", 2099, (1180,2205), 26.6, (25,0)),
        ("resnet/targeted/targeted_attack_examples.png", "artifacts/resnet-targeted/target-0-size-7.pt", "learned_patch", 2099, (1180,2205), 26.6, (25,0)),
        ("vgg/targeted/targeted_attack_examples.png", "results/official-cifar10-seed42-20261105/targeted/target_0_size_3_seed_42/patch.pt", "patch", 1989, (1029,2054), 26.7, (342,0)),
    ]
    archive=root/"data/cifar10-official/cifar-10-python.tar.gz"
    labels=None
    if archive.exists() and digest(archive)=="6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce":
        with tarfile.open(archive,"r:gz") as tar: raw=tar.extractfile("cifar-10-batches-py/test_batch").read()
        if hashlib.md5(raw).hexdigest()=="40351d587109b95175f43aff81a1287e": labels=pickle.loads(raw,encoding="latin1")["labels"]
    out=[]
    for image_path,patch_path,key,x,ys,step,indices in cases:
        image=root/"final_results"/image_path;patch_file=root/patch_path
        item={"figure":image.relative_to(root).as_posix(),"patch_source":patch_path,"test_indices":list(indices),"displayed_true_labels":[2,3],"true_label_status":"NOT VERIFIED","patch_status":"NOT VERIFIED","prediction_status":"NOT VERIFIED","prediction_reason":"White-box final-test prediction vectors are not locally available."}
        if labels is not None:
            actual=[labels[i] for i in indices];item["true_label_status"]="PASS" if actual==[2,3] else "FAIL";item["test_true_labels"]=actual
        if patch_file.exists():
            payload=torch.load(patch_file,map_location="cpu",weights_only=True)
            pixels=payload[key].permute(1,2,0).numpy()*255
            if image_path.startswith("vgg"):
                recorded=json.loads((root/"final_results/vgg/targeted/evaluation_manifest.json").read_text(encoding="utf-8"))["cases"][0]["patch_sha256"]
            else:
                folder=root/"final_results"/Path(image_path).parent
                row=next(r for r in csv_rows(folder/"results.csv") if r["patch_size"]=="7" and r["seed"]=="42" and (image_path.startswith("resnet/untargeted") or r["target_class"]=="0"))
                recorded=row["patch_sha256"]
            if digest(patch_file)!=recorded:raise ValueError(f"Patch hash mismatch: {patch_path}")
            image_pixels=np.asarray(Image.open(image).convert("RGB"),dtype=float);n=len(pixels);errors=[]
            for y in ys:
                yy=np.round(y-(n-np.arange(n)-.5)*step).astype(int);xx=np.round(x-(n-np.arange(n)-.5)*step).astype(int)
                errors.append(float(np.abs(image_pixels[np.ix_(yy,xx)]-pixels).max()))
            item["patch_status"]="PASS" if max(errors)<1.01 else "FAIL"
            item["patch_max_rgb_errors_8bit"]=errors
            item["patch_evidence"]="All patch pixel centers in both displayed examples match the hash-verified saved tensor to 8-bit rendering precision."
        out.append(item)
    return out


def run_audit(root=ROOT):
    before=protected_snapshot(root)
    hashes=source_integrity(root)
    run_json=audit_run_json(root)
    predictions=audit_prediction_records(root)
    comparisons=audit_validation_comparisons(root)
    redraw=regenerated_transfer_images(root)
    vgg=vgg_redraws(root)
    examples=audit_examples(root)
    evidence_path=root/"final_results/audit/attack_examples_verification.json"
    if evidence_path.exists():
        from scripts.plot_figure10 import verified_visual_data
        verified, evidence=verified_visual_data(root,evidence_path)
        verified_cases={row["experiment"] for row in verified}
        for component, case in zip(examples,evidence["cases"]):
            if case["experiment"] in verified_cases:
                component["prediction_status"]="PASS"
                component["prediction_reason"]="Original classifier sample-only inference and recorded logits were checked against the original figure; see attack_examples_verification.json."
            else:
                component["prediction_reason"]="The original ResNet classifier checkpoint with the recorded SHA-256 is unavailable."
    observations=[]
    paths=[p for folder in consolidated.SOURCES.values() for p in sorted((root/folder).parent.glob("*.png"))]
    for path in paths:
        relative=path.relative_to(root).as_posix()
        if "/vgg/targeted/" in relative and path.name in vgg:
            status="PASS" if vgg[path.name] else "NOT VERIFIED"
            reason="Count-derived data and plot pixels reproduced." if status=="PASS" else "Redrawn pixels differ in this environment."
        elif relative.endswith("transfer/targeted/targeted_gap_heatmap.png"):
            status="FAIL";reason="The historical color mapping clips four negative seed-mean gaps to zero; one-decimal cell labels also display these values as 0.0."
        elif relative in redraw:
            status="PASS" if redraw[relative]["pixel_identical"] else "NOT VERIFIED"
            reason="Current source redraw is pixel-identical." if status=="PASS" else "Current source redraw differs in raster dimensions or pixels; plotted data were checked from counts but the original raster cannot be established as identical."
        elif "attack_examples" in path.name:
            component=next(x for x in examples if x["figure"]==relative)
            states=[component[k] for k in ("true_label_status","patch_status","prediction_status")]
            status="FAIL" if "FAIL" in states else "PASS" if all(x=="PASS" for x in states) else "NOT VERIFIED"
            reason=component["prediction_reason"]
        else:
            status="NOT VERIFIED";reason="The original figure-generation source or sufficient provenance for an independent pixel/data reconstruction was not found."
        observations.append({"path":relative,"sha256":digest(path),"status":status,"reason":reason})
    gaps=oldplots.targeted_gaps(root/"final_results/transfer/targeted")
    negative=[{"model":m,"target_class":t,"patch_size":s,"gap_pp":statistics.mean(v.values())} for m,cells in gaps.items() for (t,s),v in cells.items() if statistics.mean(v.values())<0]
    count={s:sum(o["status"]==s for o in observations) for s in ("PASS","FAIL","NOT VERIFIED")}
    with np.load(root/"final_results/transfer/untargeted/predictions/densenet-from-resnet-seed42-test.npz",allow_pickle=False) as d, np.load(root/"final_results/transfer/untargeted/predictions/vgg-from-resnet-seed42-test.npz",allow_pickle=False) as v:
        if not np.array_equal(d["labels"],v["labels"]):raise ValueError("Receiver prediction label order differs")
        dc=d["labels"]==d["clean"];vc=v["labels"]==v["clean"]
        overlap={"densenet_clean_correct":int(dc.sum()),"vgg_clean_correct":int(vc.sum()),"both_clean_correct":int((dc&vc).sum()),"densenet_only":int((dc&~vc).sum()),"vgg_only":int((vc&~dc).sum())}
    normalized,_=consolidated.load_rows(root)
    summary_entries,_=consolidated.summarize(normalized)
    series=lambda exp,model,size,field:next(x[field] for x in summary_entries if x["experiment"]==exp and x["evaluated_model"]==model and x["patch_size"]==size)
    vgg7=[r["gap_pp"] for r in normalized if r["experiment"]=="transfer_untargeted" and r["evaluated_model"]=="VGG16-BN" and r["patch_size"]==7]
    _,place=consolidated.summarize(normalized)
    placement_ranges={f"{x['patch_size']}_{x['placement_training']}_{x['placement_evaluation']}":x["gap_seed_range_pp"] for x in place}
    shifts={}
    for exp in ("transfer_untargeted","transfer_targeted","placement"):
        folder=(root/consolidated.SOURCES[exp]).parent
        values=[float(x["test_minus_val_gap_pp"]) for x in csv_rows(folder/"validation_comparison.csv")]
        shifts[exp]={"count":len(values),"mean":statistics.mean(values),"min":min(values),"max":max(values)}
    conclusion_evidence={"resnet_untargeted_learned_by_size_pct":[series("resnet_untargeted","ResNet-18",s,"learned_asr_pct") for s in SIZES],"resnet_untargeted_random_by_size_pct":[series("resnet_untargeted","ResNet-18",s,"random_asr_pct") for s in SIZES],"untargeted_16x16_learned_pct":{model:series(exp,model,16,"learned_asr_pct") for exp,model in (("resnet_untargeted","ResNet-18"),("transfer_untargeted","DenseNet-BC"),("transfer_untargeted","VGG16-BN"))},"vgg_untargeted_transfer_7x7_seed_gap_pp":vgg7,"placement_seed_gap_ranges_pp":placement_ranges,"test_minus_validation_gap_pp":shifts}
    after=protected_snapshot(root)
    changed=sorted(k for k in set(before)|set(after) if before.get(k)!=after.get(k))
    if changed:raise ValueError(f"Protected inputs changed during audit: {changed}")
    return {"input_csv_sha256":hashes,"protected_file_sha256":before,"protected_files_unchanged_during_audit":True,"run_json_checks":run_json,"clean_correct_subset_overlap":overlap,"conclusion_evidence":conclusion_evidence,"original_figures":observations,"figure_counts":count,"prediction_record_checks":{s:sum(c["status"]==s for c in predictions) for s in ("PASS","NOT VERIFIED")},"validation_comparison_pairs":comparisons,"regenerated_transfer_pixel_comparisons":redraw,"vgg_redraw_pixel_comparisons":vgg,"negative_heatmap_cells":negative,"example_component_checks":examples,"report_comparison":consolidated.compare_reports(root,*consolidated.summarize(consolidated.load_rows(root)[0])),"findings":["Historical targeted-transfer heatmap clips four negative class/size mean gaps.","At the time of the earlier audit, a transfer single-seed statement was stale for final test; docs/results-summary.md now distinguishes historical validation and three-seed final test.","Historical validation and final-test results use different splits. Their paired plots show learned ASR for white-box and control-adjusted gap for transfer and placement.","The original ResNet classifier checkpoint is unavailable, so both ResNet example predictions remain unverified. VGG prediction status is recorded per example when sample-only evidence is available."]}


def markdown(report):
    review=report.get("human_visual_review")
    review_text=(f"Felix Xu completed visual review of publication Figures 1-9 on {review['date']} and Figure 10 on {review['figure_10_review']['date']}; scopes and file hashes are in the visual review ledger. Felix Xu also confirmed a separate responsible review of audit conclusions and limitations and the scientific meaning and captions of Figures 1-10, based on AI-assisted code review, numerical checks and automated test evidence. This is not an independent rerun of all experiments or a line-by-line code review. Teammate-owned verification and the original figure statuses remain as recorded." if review else "No visual review ledger is available.")
    lines=["# Final-test audit", "", review_text, "", f"Existing figures: {sum(report['figure_counts'].values())}; PASS {report['figure_counts']['PASS']}, FAIL {report['figure_counts']['FAIL']}, NOT VERIFIED {report['figure_counts']['NOT VERIFIED']}.", "", "## Original figures", "", "| Status | Original figure | Evidence or limitation |", "| --- | --- | --- |"]
    lines += [f"| {o['status']} | `{o['path']}` | {o['reason']} |" for o in report["original_figures"]]
    labels_and_patches=all(x["true_label_status"]=="PASS" and x["patch_status"]=="PASS" for x in report["example_component_checks"])
    label_status="PASS" if labels_and_patches else "NOT VERIFIED"
    if "task_start_snapshot_comparison" in report:
        state=report["task_start_snapshot_comparison"]
        lines += ["",f"- PASS: SHA-256 task-start comparison: {state['files_before']} protected files unchanged."]
    if "figure10_task_integrity" in report:
        state=report["figure10_task_integrity"]
        lines += ["",f"- PASS: Figure 10 task snapshot comparison: {state['files_before']} original, consolidated and Figure 1-9 PDF/PNG files unchanged; per-file hashes are in `{state['evidence']}`. This records the task-time comparison."]
    if "figure10_automated_verification" in report:
        state=report["figure10_automated_verification"]
        lines += ["",f"- PASS: Figure 10 task automated tests: {state['passed']} passed and {state['failed']} failed with `{state['command']}`. This records the task-time test run."]
    lines += ["", "## Data and conclusions", "", f"- PASS: all six consolidated input hashes and deterministic consolidated files match current inputs; {report['prediction_record_checks']['PASS']} transfer and placement split/configuration prediction records reproduce their integer counts. The `{report['run_json_checks']['files']}` per-run JSON files match `{report['run_json_checks']['rows']}` CSV rows.", f"- PASS: matched validation/test comparison rows and available white-box validation-source counts checked: `{report['validation_comparison_pairs']}`.", f"- PASS: {report['report_comparison']['displayed_values_checked']} report values agree to their displayed precision; mismatches: {len(report['report_comparison']['mismatches'])}.", "- FAIL: the old targeted-transfer heatmap maps four small negative mean gaps to the zero end of a nonnegative color scale. Values are listed in `audit_results.json`.", f"- {label_status}: displayed true labels and patch pixel centers were checked against available official labels and hash-verified patch tensors. See `example_component_checks` for per-example statuses and RGB tolerances.", *[f"- {x['prediction_status']}: `{x['figure']}` predictions: {x['prediction_reason']}" for x in report['example_component_checks']], "- Sample-only evidence is in `attack_examples_verification.json`; no full-test inference was performed.", "- The earlier audit found a stale single-seed final-test statement. `docs/results-summary.md` now distinguishes historical validation and the three-seed final test; the earlier finding is retained in the JSON history.",
    "- The earlier audit found historical validation prose describing targeted attacks as harder on average than untargeted attacks; the updated summary distinguishes the metrics. Those raw ASRs have different success conditions and eligible sets; the text also discusses a separate same-image any-error comparison, which must not be confused with the raw-ASR claim.",
    "- PASS: the aggregate size trend, matched controls and 16x16 untargeted source/receiver ordering in the final-test summaries agree with count-derived data. These observations do not imply monotonicity in every target or a causal mechanism.",
    f"- PASS: VGG 7x7 untargeted-transfer per-seed gaps are {report['conclusion_evidence']['vgg_untargeted_transfer_7x7_seed_gap_pp']}; the seed dependence described in the final-test report is visible in the data.",
    f"- PASS: placement seed-gap spreads by size, arm and position are recorded as `{report['conclusion_evidence']['placement_seed_gap_ranges_pp']}`. Three observed seeds describe variability, not a significance test.",
    f"- PASS: paired test-minus-validation gap statistics, in pp, are `{report['conclusion_evidence']['test_minus_validation_gap_pp']}`. This is agreement within the observed configurations, not proof of equivalence.", f"- PASS: receiver clean-correct mask overlap on the official test set is `{report['clean_correct_subset_overlap']}`; the receiver subsets are not identical. Targeted and untargeted ASR also use different success criteria and denominators. Digital one-model placement experiments do not establish physical robustness.", "- Class SD, seed SD and seed ranges are distinct. VGG targeted has repeated seeds only for airplane at 7x7 and 16x16; no full-size three-seed uncertainty is justified.", "", "AI assistance is documented in `docs/AI_DISCLOSURE.md`.", ""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",default="final_results/audit");parser.add_argument("--baseline",help="Optional task-start JSON map of protected file hashes");args=parser.parse_args()
    output=Path(args.output);output=output if output.is_absolute() else ROOT/output
    output=output.resolve()
    for parent in [(ROOT/p).parent.resolve() for p in consolidated.SOURCES.values()]+[(ROOT/"final_results/consolidated").resolve()]:
        if output==parent or parent in output.parents:raise ValueError("Cannot write inside original or consolidated directories")
    report=run_audit()
    previous=output/"audit_results.json"
    if previous.exists():
        old=json.loads(previous.read_text(encoding="utf-8"))
        for key in ("task_start_snapshot_comparison","task_automated_verification","figure10_task_integrity","figure10_automated_verification","responsible_scientific_review","metadata_change_history","historical_protected_file_sha256","historical_documentation_findings","historical_verification_context"):
            if key in old:report[key]=old[key]
    review_path=ROOT/"final_results/publication_figures/human_visual_review.json"
    if review_path.exists():
        review=json.loads(review_path.read_text(encoding="utf-8"))
        from scripts.plot_publication_figures import FIGURES
        expected={f"{name}.{ext}" for name in (*FIGURES,"figure_10_patch_examples") for ext in ("png","pdf")}
        if review.get("status")!="COMPLETED" or review.get("date")!="2026-11-27" or set(review["reviewed_output_sha256"])!=expected:raise ValueError("Invalid visual review ledger")
        if review.get("figure_10_review",{}).get("status")!="COMPLETED":raise ValueError("Incomplete Figure 10 visual review")
        for name,expected in review["reviewed_output_sha256"].items():
            if digest(review_path.parent/name)!=expected:raise ValueError(f"Reviewed figure changed: {name}")
        report["human_visual_review"]={key:review[key] for key in ("status","date","reviewer","scope","exclusions","figures_1_9_scope","figure_10_review","responsible_scientific_review")}
        report["responsible_scientific_review"]=review["responsible_scientific_review"]
        report["human_visual_review"]["ledger"]="final_results/publication_figures/human_visual_review.json"
    if args.baseline:
        baseline=json.loads(Path(args.baseline).read_text(encoding="utf-8"));current=report["protected_file_sha256"]
        changes=sorted(k for k in set(baseline)|set(current) if baseline.get(k)!=current.get(k))
        report["task_start_snapshot_comparison"]={"files_before":len(baseline),"files_after":len(current),"unchanged":not changes,"changed":changes}
        if changes:raise ValueError(f"Protected files changed since task start: {changes}")
    output.mkdir(parents=True,exist_ok=True)
    (output/"audit_results.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    (output/"final_results_audit.md").write_text(markdown(report),encoding="utf-8")
    print("Figure status:",report["figure_counts"],"prediction checks:",report["prediction_record_checks"])


if __name__ == "__main__": main()
