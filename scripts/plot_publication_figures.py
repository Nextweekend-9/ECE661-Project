"""Produce publication figures from the audited consolidated final-test data."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from scripts import consolidate_final_results as c
from scripts.audit_final_results import source_integrity, audit_validation_comparisons

ROOT = Path(__file__).resolve().parents[1]
SIZES = c.SIZES
CLASSES = c.CLASS_NAMES
COLORS = {"ResNet-18":"#0072B2", "VGG16-BN":"#D55E00", "DenseNet-BC":"#009E73"}
MARKERS = {"ResNet-18":"o", "VGG16-BN":"s", "DenseNet-BC":"^"}
FIGURES = {
 "figure_01_resnet_untargeted": "ResNet-18 untargeted white-box learned and matched random ASR on the official test set. Points are means of seeds 42, 43 and 44; bands show the seed minimum to maximum.",
 "figure_02_targeted_whitebox": "Targeted white-box learned and matched random ASR. Each target is averaged over its available seeds, then the ten target means are equally weighted. VGG has three seeds only for airplane at 7x7 and 16x16. No error bars are shown.",
 "figure_03_targeted_whitebox_asr": "Targeted white-box learned ASR by target and patch size. Each cell averages the available seeds for that class and size; the common color scale is 0 to 100%.",
 "figure_04_targeted_whitebox_gap": "Targeted white-box learned minus random gap by target and patch size. Cells are means over available seeds; the common diverging scale is -100 to +100 percentage points.",
 "figure_05_untargeted_transfer": "Untargeted learned and random ASR for the ResNet source and the two receivers. Points are seed means; shaded bands show the seed minimum to maximum. Each receiver uses its own clean-correct test images.",
 "figure_06_targeted_transfer": "Targeted learned and random ASR for the ResNet source and the two receivers. Each point gives equal weight to the ten target-class seed means. No uncertainty bars are shown; receiver-specific eligible subsets differ.",
 "figure_07_targeted_transfer_gap": "Targeted transfer learned minus random gap by receiving model, target, and patch size. Cells average seeds 42, 43 and 44. The diverging scale is -100 to +100 percentage points, shared with the white-box gap heatmap.",
 "figure_08_placement": "DenseNet placement extension. Bars give the seed-mean learned minus shared-control gap for each training arm and test position; lines span the seed minimum to maximum and markers show the three individual seeds. The random arm trains in the bottom-right square and held-out evaluation uses the top-left block.",
 "figure_09_validation_test": "Matched validation and test configurations. Left panels show learned ASR; right panels show learned minus random gap. ResNet white-box validation controls come from the original validation artifacts. Each marker represents one configuration, not an independent test image.",
}


def csv_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def load_data(root=ROOT):
    source_integrity(root)
    summary=json.loads((root/"final_results/consolidated/summary.json").read_text(encoding="utf-8"))
    results=csv_rows(root/"final_results/consolidated/all_test_results.csv")
    if len(results)!=464 or any(r["split"]!="test" for r in results): raise ValueError("Unexpected consolidated data")
    return summary,results


def select(summary,experiment,model,size):
    return next(r for r in summary["attack_summary"] if r["experiment"]==experiment and r["evaluated_model"]==model and r["patch_size"]==size)


def plot_series(ax,summary,experiment,model,band=False):
    entries=[select(summary,experiment,model,s) for s in SIZES]
    for field,style,label in (("learned_asr_pct","-","Learned"),("random_asr_pct","--","Random")):
        vals=[r[field] for r in entries]
        ax.plot(SIZES,vals,style,color=COLORS[model],marker=MARKERS[model],label=f"{model} {label}")
        if band:
            prefix="learned" if field.startswith("learned") else "random"
            lo=[r[f"{prefix}_seed_min_pct"] for r in entries];hi=[r[f"{prefix}_seed_max_pct"] for r in entries]
            if any(v is None for v in lo+hi):raise ValueError("Incomplete seed coverage for range")
            ax.fill_between(SIZES,lo,hi,color=COLORS[model],alpha=.11,label="Seed range (min-max)" if field=="learned_asr_pct" else None)
    ax.set_xticks(SIZES);ax.set_xlabel("Patch side (pixels)");ax.set_ylabel("ASR (%)");ax.set_ylim(0,105);ax.grid(axis="y",alpha=.2)


def target_matrix(summary,experiment,model,metric):
    return np.array([[next(k[metric]["mean"] for k in select(summary,experiment,model,s)["per_target_class"] if k["target_class"]==t) for t in range(10)] for s in SIZES])


def heatmap(fig,axes,panels,metric):
    vmin,vmax,cmap=(-100,100,"RdBu_r") if metric=="gap_pp" else (0,100,"viridis")
    for ax,(title,matrix) in zip(axes,panels):
        image=ax.imshow(matrix,vmin=vmin,vmax=vmax,cmap=cmap,aspect="auto")
        ax.set_xticks(range(10),CLASSES,rotation=45,ha="right");ax.set_yticks(range(4),[f"{s}x{s}" for s in SIZES]);ax.set_title(title)
        for i in range(4):
            for j in range(10):
                value=matrix[i,j]
                color="white" if (metric!="gap_pp" and value<35) or (metric=="gap_pp" and abs(value)>65) else "black"
                ax.text(j,i,f"{value:.2f}",ha="center",va="center",fontsize=5.8,color=color)
        ax.set_xlabel("Target class");ax.set_ylabel("Patch size")
    color_axis=fig.add_axes([.90,.23,.018,.54])
    fig.colorbar(image,cax=color_axis,label="Gap over random (pp)" if metric=="gap_pp" else "Targeted ASR (%)")


def whitebox_validation_random(root, exp, row):
    seed,size=int(row["seed"]),int(row["patch_size"])
    targeted=exp=="resnet_targeted"
    if not targeted and seed==42:
        d=json.loads((root/"artifacts/transfer/resnet-white-box.json").read_text(encoding="utf-8"))
        entry=next(x for x in d["results"] if x["patch_size"]==size)
        v=entry["random_patch_asr"]
        return 100*v["successes"]/v["total"]
    name="resnet-targeted" if targeted else "resnet-untargeted"
    if seed!=42:name+=f"-seed{seed}"
    d=json.loads((root/"artifacts"/name/"manifest.json").read_text(encoding="utf-8"))
    entry=next(x for x in d["patches"] if x.get("patch_size",x.get("size"))==size and (not targeted or x["target_class"]==int(row["target_class"])))
    return 100*entry["random_successes"]/entry["eligible_count"]


def validation_points(root=ROOT):
    test_rows=csv_rows(root/"final_results/consolidated/all_test_results.csv")
    points=[]
    for exp,path in c.SOURCES.items():
        folder=(root/path).parent
        for r in csv_rows(folder/"validation_comparison.csv"):
            if exp.startswith("transfer_"):
                model={"vgg":"VGG16-BN","densenet":"DenseNet-BC"}[r["receiving_model"]]
                lv,tv=100*float(r["val_learned_asr"]),100*float(r["test_learned_asr"])
                vg,tg=float(r["val_gap_pp"]),float(r["test_gap_pp"])
            elif exp=="placement":
                model="DenseNet-BC";lv,tv=100*float(r["val_learned_asr"]),100*float(r["test_learned_asr"]);vg,tg=float(r["val_gap_pp"]),float(r["test_gap_pp"])
            elif exp=="vgg_targeted":
                model="VGG16-BN";lv,tv=float(r["validation_asr_pct"]),float(r["test_asr_pct"]);vg=lv-float(r["validation_random_asr_pct"]);tg=tv-float(r["test_random_asr_pct"])
            else:
                model="ResNet-18";lv,tv=float(r["validation_learned_asr_pct"]),float(r["test_learned_asr_pct"])
                original=next(x for x in test_rows if x["experiment"]==exp and x["patch_size"]==r["patch_size"] and x["patch_seed"]==r["seed"] and x["target_class"]==r["target_class"])
                vg=lv-whitebox_validation_random(root,exp,r);tg=float(original["gap_pp"])
            attack="untargeted" if exp=="placement" or exp.endswith("untargeted") else "targeted"
            points.append(dict(experiment=exp,model=model,attack_type=attack,learned_val=lv,learned_test=tv,gap_val=vg,gap_test=tg))
    return points


def figure_data(root=ROOT):
    summary,rows=load_data(root)
    verification=audit_validation_comparisons(root)
    if verification["whitebox_validation_sources_verified"] != 176: raise ValueError("Missing original white-box validation sources required for Figure 9")
    return {"attack_summary":summary["attack_summary"],"placement_summary":summary["placement_summary"],"validation_points":validation_points(root)}


def render(name,data):
    summary={"attack_summary":data["attack_summary"]}
    if name=="figure_01_resnet_untargeted":
        fig,ax=plt.subplots(figsize=(5.2,3.3));plot_series(ax,summary,"resnet_untargeted","ResNet-18",True);ax.legend(loc="upper left");ax.set_title("ResNet-18 untargeted white-box")
    elif name=="figure_02_targeted_whitebox":
        fig,axes=plt.subplots(1,2,figsize=(8.2,3.3),sharey=True)
        for ax,exp,model in zip(axes,("resnet_targeted","vgg_targeted"),("ResNet-18","VGG16-BN")):
            plot_series(ax,summary,exp,model);ax.set_title(model);ax.legend(loc="upper left")
    elif name in ("figure_03_targeted_whitebox_asr","figure_04_targeted_whitebox_gap","figure_07_targeted_transfer_gap"):
        metric="learned_asr_pct" if name=="figure_03_targeted_whitebox_asr" else "gap_pp"
        specs=(("resnet_targeted","ResNet-18"),("vgg_targeted","VGG16-BN")) if name!="figure_07_targeted_transfer_gap" else (("transfer_targeted","DenseNet-BC"),("transfer_targeted","VGG16-BN"))
        fig,axes=plt.subplots(2,1,figsize=(8.2,6.2));heatmap(fig,axes,[(model,target_matrix(summary,exp,model,metric)) for exp,model in specs],metric);fig.subplots_adjust(left=.1,right=.88,bottom=.14,top=.95,hspace=.72)
    elif name in ("figure_05_untargeted_transfer","figure_06_targeted_transfer"):
        targeted=name=="figure_06_targeted_transfer"; wb="resnet_targeted" if targeted else "resnet_untargeted"; trans="transfer_targeted" if targeted else "transfer_untargeted"
        fig,axes=plt.subplots(1,3,figsize=(9.2,3.3),sharey=True)
        for ax,exp,model in zip(axes,(wb,trans,trans),("ResNet-18","DenseNet-BC","VGG16-BN")):
            plot_series(ax,summary,exp,model,not targeted);ax.set_title(model+(" source" if model=="ResNet-18" else " receiver"));ax.legend(loc="upper left",fontsize=6)
    elif name=="figure_08_placement":
        fig,axes=plt.subplots(1,2,figsize=(8.2,3.4),sharey=True)
        colors={"fixed_bottom_right":"#0072B2","random_bottom_right_training_region":"#D55E00"}
        for ax,size in zip(axes,(7,16)):
            for i,ev in enumerate(("fixed_bottom_right","held_out_top_left")):
                for j,train in enumerate(colors):
                    r=next(x for x in data["placement_summary"] if x["patch_size"]==size and x["placement_evaluation"]==ev and x["placement_training"]==train)
                    x=i+(j-.5)*.34;ax.bar(x,r["gap_pp"],width=.31,color=colors[train],label=("Fixed training" if j==0 else "Random training") if i==0 else None)
                    ax.vlines(x,r["gap_seed_min_pp"],r["gap_seed_max_pp"],color="black",linewidth=1.2)
                    for item,mark in zip(r["size_level_seed_values"],("o","s","^")):
                        ax.scatter(x,item["gap_pp"],marker=mark,s=22,facecolor="white",edgecolor="black",zorder=4)
            ax.axhline(0,color="black",linewidth=.7);ax.set_xticks([0,1],["Bottom-right","Held-out top-left"]);ax.set_title(f"{size}x{size} patch");ax.set_ylabel("Gap over shared random (pp)");ax.grid(axis="y",alpha=.2)
        handles,labels=axes[0].get_legend_handles_labels();handles += [Line2D([],[],color="black",marker=m,linestyle="none",markerfacecolor="white",label=f"Seed {s}") for m,s in zip(("o","s","^"),(42,43,44))];labels += [f"Seed {s}" for s in (42,43,44)];handles.append(Line2D([],[],color="black",linewidth=1.2,label="Seed range (min-max)"));labels.append("Seed range (min-max)");fig.legend(handles,labels,loc="upper center",ncol=3,frameon=False,fontsize=7);fig.tight_layout(rect=(0,0,1,.84))
    elif name=="figure_09_validation_test":
        fig,axes=plt.subplots(2,2,figsize=(8.2,7.0));point_markers={"resnet_untargeted":"o","resnet_targeted":"o","vgg_targeted":"s","transfer_untargeted":"^","transfer_targeted":"^","placement":"D"}
        for i,attack in enumerate(("untargeted","targeted")):
            for j,metric in enumerate(("learned","gap")):
                ax=axes[i,j]
                for exp in c.SOURCES:
                    points=[p for p in data["validation_points"] if p["experiment"]==exp and p["attack_type"]==attack and p[metric+"_val"] is not None]
                    for model in COLORS:
                        selected=[p for p in points if p["model"]==model]
                        if selected:ax.scatter([p[metric+"_val"] for p in selected],[p[metric+"_test"] for p in selected],s=13,alpha=.55,color=COLORS[model],marker=point_markers[exp],label=f"{model} ({exp})")
                lim=(-5,105) if metric=="gap" else (0,100);ax.plot(lim,lim,":",color="black");ax.set_xlim(*lim);ax.set_ylim(*lim);ax.set_aspect("equal");ax.set_xlabel("Validation "+("ASR (%)" if metric=="learned" else "gap (pp)"));ax.set_ylabel("Test "+("ASR (%)" if metric=="learned" else "gap (pp)"));ax.set_title(f"{attack.capitalize()} {'learned ASR' if metric=='learned' else 'gap'}");ax.grid(alpha=.15);ax.legend(fontsize=5.4,loc="upper left")
        fig.tight_layout()
    else:raise ValueError(name)
    if name not in ("figure_03_targeted_whitebox_asr","figure_04_targeted_whitebox_gap","figure_07_targeted_transfer_gap","figure_08_placement","figure_09_validation_test"):fig.tight_layout()
    return fig


def input_paths(name,root=ROOT):
    paths=["final_results/consolidated/summary.json","final_results/consolidated/all_test_results.csv"]
    if name=="figure_09_validation_test":
        paths += [str(Path(p).with_name("validation_comparison.csv")).replace("\\","/") for p in c.SOURCES.values()]
        paths += ["artifacts/transfer/resnet-white-box.json"]
        paths += [f"results/official-cifar10-seed42-20261105/targeted/target_{r['target_class']}_size_{r['patch_size']}_seed_{r['seed']}/summary.json" for r in csv_rows(root/"final_results/vgg/targeted/validation_comparison.csv")]
        paths += [f"artifacts/{attack}{suffix}/manifest.json" for attack in ("resnet-targeted","resnet-untargeted") for suffix in ("", "-seed43", "-seed44") if not (attack=="resnet-untargeted" and suffix=="")]
    return paths



METADATA_EXCLUSIONS = {
    "final_results/consolidated/summary.json": (("ai_assistance",), ("human_review",)),
    "final_results/vgg/targeted/evaluation_manifest.json": (("ai_assistance",), ("human_verification",), ("automated_verification", "human_verification")),
    "final_results/audit/attack_examples_verification.json": (("ai_assistance",),),
}


def semantic_input_sha256(name, path):
    """Hash JSON content after removing only explicitly allowed metadata fields."""
    value=json.loads(Path(path).read_text(encoding="utf-8"))
    for fields in METADATA_EXCLUSIONS[name]:
        node=value
        for key in fields[:-1]:
            node=node.get(key, {})
        node.pop(fields[-1], None)
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def accepted_input_revision(manifest, name, original, current, root=ROOT):
    """Accept only explicitly recorded metadata-only revisions of original inputs."""
    if original == current:
        return True
    if name not in METADATA_EXCLUSIONS:
        return False
    return any(item["path"] == name and item["original_sha256"] == original
               and item["current_sha256"] == current
               and item.get("unchanged_content_sha256") == semantic_input_sha256(name, root/name)
               for item in manifest.get("metadata_input_revisions", []))


def preserve_reviewed(output, data_hash, sources, root=ROOT):
    """Keep the exact user-reviewed files and carry their narrowly scoped review."""
    ledger=json.loads((output/"human_visual_review.json").read_text(encoding="utf-8"))
    if ledger.get("status")!="COMPLETED" or ledger.get("date")!="2026-11-27" or ledger.get("reviewer")!="Felix Xu":raise ValueError("Invalid visual review ledger")
    recorded=ledger["reviewed_output_sha256"]
    expected_names={f"{name}.{ext}" for name in (*FIGURES,"figure_10_patch_examples") for ext in ("png","pdf")}
    if set(recorded)!=expected_names:raise ValueError("Visual review ledger does not cover Figures 1-10")
    figure10_review=ledger["figure_10_review"]
    if figure10_review.get("status")!="COMPLETED":raise ValueError("Figure 10 visual review is incomplete")
    for name,digest in recorded.items():
        if hashlib.sha256((output/name).read_bytes()).hexdigest()!=digest:raise ValueError(f"Reviewed figure changed: {name}")
    manifest=json.loads((output/"figure_manifest.json").read_text(encoding="utf-8"))
    if manifest["plot_data_sha256"]!=data_hash:raise ValueError("Reviewed plot data changed; a new review is required")
    previous={item["id"]:item for item in manifest["figures"]}
    if not set(FIGURES).issubset(previous):raise ValueError("Reviewed figure metadata missing")
    for name in FIGURES:
        entry=previous[name]
        if set(entry["input_sha256"])!=set(sources[name]) or any(not accepted_input_revision(manifest, path, old, sources[name][path], root) for path,old in entry["input_sha256"].items()) or entry["output_sha256"]!={f:recorded[f] for f in entry["files"]}:raise ValueError(f"Reviewed figure provenance changed: {name}")
        entry["human_visual_review"]={"status":"COMPLETED","reviewer":ledger["reviewer"],"date":ledger["date"],"scope":ledger["figures_1_9_scope"]}
        entry["verification"]="Automated count/source and plotting-data checks; Felix Xu completed visual and separately scoped scientific review. See the review ledger for scope and limitations."
    extra=previous.get("figure_10_patch_examples")
    if not extra or set(extra["files"])!={"figure_10_patch_examples.png","figure_10_patch_examples.pdf"} or extra["output_sha256"]!={f:recorded[f] for f in extra["files"]}:raise ValueError("Reviewed Figure 10 metadata changed")
    for name,digest in extra["input_sha256"].items():
        if not accepted_input_revision(manifest, name, digest, hashlib.sha256((root/name).read_bytes()).hexdigest(), root):raise ValueError(f"Figure 10 input changed: {name}")
    extra["human_visual_review"]=figure10_review.copy()
    extra["verification"]="Sample-only original-model inference and input hashes verified for VGG; Felix Xu completed visual and separately scoped scientific review. See the review ledger for scope and limitations."
    manifest["human_visual_review"]={"status":"COMPLETED","reviewer":ledger["reviewer"],"date":ledger["date"],"scope":ledger["scope"],"exclusions":ledger["exclusions"],"figure_10_review":figure10_review,"ledger":"human_visual_review.json"}
    manifest["responsible_scientific_review"]=ledger["responsible_scientific_review"]
    manifest["metadata_generator_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest.pop("ai_assistance",None)
    (output/"figure_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    captions="# Candidate figure captions\n\n"+"\n\n".join(f"**Figure {i}.** {cap}" for i,cap in enumerate(FIGURES.values(),1))
    captions += "\n\n**Figure 10.** " + (extra["caption"] if extra else "Omitted: insufficient verified example records.")+"\n"
    (output/"figure_captions.md").write_text(captions,encoding="utf-8")
    text=f"# Publication figures\n\nFelix Xu completed visual review of Figures 1-9 on {ledger['date']} and Figure 10 on {figure10_review['date']}. The ledger records the distinct scopes and exact PDF and PNG hashes. Felix Xu also reviewed the scientific meaning and captions of Figures 1-10. This review used AI-assisted code review, numerical verification and automated test evidence; it was not an independent rerun of all experiments or line-by-line code review. Original figure limitations and teammate verification remain as recorded in the audit.\n\n"
    text += "These are the preferred figures for the final report. Figure 10 contains the verified VGG targeted original examples only; ResNet examples are excluded because their original classifier checkpoint is unavailable.\n\n"
    text += "Figures use white backgrounds, DejaVu Sans and consistent accessible colors. Sources, original and metadata-revision hashes, metrics and captions are in `figure_manifest.json` and `figure_captions.md`. Figure 9 requires the local original VGG validation summary files listed in its manifest. ASR is percent; gap is percentage points. Class SD and seed variability are distinct; VGG targeted seed coverage is incomplete. Different attack types and receiver models use different eligible image sets.\n\nRun `python -m scripts.plot_publication_figures` or `python -m scripts.plot_figure10` to check and preserve reviewed outputs. New or changed figures require a new review. AI assistance is documented in `../../docs/AI_DISCLOSURE.md`.\n"
    (output/"README.md").write_text(text,encoding="utf-8")
    return manifest


def build(output,root=ROOT):
    data=figure_data(root)
    output=Path(output)
    if not output.is_absolute():output=root/output
    output=output.resolve()
    for source in list(c.SOURCES.values())+["final_results/consolidated/summary.json"]:
        parent=(root/source).parent.resolve()
        if output==parent or parent in output.parents:raise ValueError("Output is inside an original experiment directory")
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()) and not (output/"figure_manifest.json").exists():raise FileExistsError("Refusing to overwrite unrecognized files")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.titlesize":9,"axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7,"legend.fontsize":7,"legend.handlelength":3.5,"lines.linewidth":1.5,"lines.markersize":4,"pdf.fonttype":42,"ps.fonttype":42,"figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white"})
    plot_data_hash=hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",", ":")).encode("utf-8")).hexdigest()
    sources={name:{p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in input_paths(name,root)} for name in FIGURES}
    if (output/"human_visual_review.json").exists():
        return preserve_reviewed(output,plot_data_hash,sources,root)
    manifest={"scope":"Official CIFAR-10 final test except explicitly marked validation comparisons", "style":"White background, DejaVu Sans, colorblind-friendly model palette, model markers, solid learned and dashed random, linear axes; ASR 0-100%, gaps -100 to 100 pp.", "plot_data_sha256":plot_data_hash, "generator_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "figures":[], "skipped":[{"id":"figure_10_patch_examples","status":"NOT VERIFIED","reason":"Figure 10 is generated separately from the verified existing VGG examples; the original ResNet checkpoint remains unavailable."}]}
    for name,caption in FIGURES.items():
        fig=render(name,data);png=output/(name+".png");pdf=output/(name+".pdf");fig.savefig(png,dpi=300);fig.savefig(pdf,metadata={"Creator":"ECE661 publication figure script","CreationDate":None,"ModDate":None});plt.close(fig)
        manifest["figures"].append({"id":name,"files":[png.name,pdf.name],"input_sha256":sources[name],"output_sha256":{png.name:hashlib.sha256(png.read_bytes()).hexdigest(),pdf.name:hashlib.sha256(pdf.read_bytes()).hexdigest()},"aggregation":"Equal seed means within target followed by equal target means for targeted; equal seed means for untargeted; paired positions for placement.","units":"percent ASR and/or percentage-point gap, as labeled", "uncertainty":"Seed min-max bands" if name in ("figure_01_resnet_untargeted","figure_05_untargeted_transfer") else "Seed min-max lines and individual seed markers" if name=="figure_08_placement" else "No error bars", "verification":"Automated count/source and plotting-data checks; human visual review pending.", "caption":caption})
    (output/"figure_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    (output/"figure_captions.md").write_text("# Candidate figure captions\n\n"+"\n\n".join(f"**Figure {i}.** {cap}" for i,cap in enumerate(FIGURES.values(),1))+"\n\n**Figure 10.** Not generated by this script. Use the separately verified VGG example workflow when its inputs are available.\n",encoding="utf-8")
    (output/"README.md").write_text("# Publication figure candidates\n\nFigures 1-9 are available in PDF and 300 DPI PNG; Figure 10 is generated separately from the verified VGG example evidence when the required inputs are available. The figures use the consolidated official-test data, except the explicitly labeled validation/test comparisons. Each figure's sources, hashes, statistics, units and verification status are recorded in `figure_manifest.json`; captions are in `figure_captions.md`.\n\nThe plots use white backgrounds, DejaVu Sans, consistent colorblind-friendly model colors and markers, solid learned and dashed random lines, and linear axes. Targeted ASR and gap heatmaps use separate, shared 0 to 100% and -100 to 100 pp scales respectively. Bands and lines show seed min-max only where stated. VGG targeted seed coverage is incomplete; no size-level seed uncertainty is shown for it. Class SD is not seed SD. Placement arms share a control for each matched seed and position. Targeted and untargeted ASR use different criteria and denominators; different receiver models have different clean-correct subsets.\n\nReproduce from the repository root: `python -m scripts.plot_publication_figures`. Figure 9 also requires the 44 local original VGG validation summary files listed in its manifest; generation stops if these verification inputs are missing. Automated checks are recorded in the separate audit and tests. Newly generated files require their own visual and scientific review. AI assistance is documented in `../../docs/AI_DISCLOSURE.md`.\n",encoding="utf-8")
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",default="final_results/publication_figures");args=parser.parse_args();manifest=build(args.output);print(f"Publication metadata updated for {len(manifest['figures'])} figures; reviewed outputs are preserved when present.")


if __name__=="__main__":main()
