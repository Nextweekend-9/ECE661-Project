"""Explicit official-data workflow; historical HW2 entry points stay untouched."""

import argparse
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from attacks.targeted import freeze_classifier, optimize_targeted_patch, patch_statistics, targeted_loss
from datasets.augmentation import AugmentedDataset
from datasets.official_cifar10 import CLASS_NAMES, OfficialCIFAR10, prepare_dataset, sha256
from evaluation.clean import evaluate_clean
from evaluation.targeted import evaluate_targeted
from models import VGG16BN
from scripts.pilot_targeted_patch import model_state_snapshot, state_fingerprint, write_csv
from scripts.targeted_step_study import RecordedTrainingSubset, assert_model_unchanged
from training.vgg import (TrainConfig, load_checkpoint, make_loader, make_optimizer_scheduler,
                          save_checkpoint, seed_everything, synchronize, train_one_epoch, write_history)


SIZES = (3, 5, 7, 16)


def case_name(spec):
    """Keep the existing official experiment directory names unchanged."""
    return f'target_{spec["target"]}_size_{spec["size"]}_seed_{spec["seed"]}'


@dataclass(frozen=True)
class OfficialTrainConfig(TrainConfig):
    dataset_source: str = "official_cifar10"
    split_sha256: str = ""
    class_names: tuple = CLASS_NAMES


def fresh_directory(path):
    path = Path(path).resolve()
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Refusing to overwrite existing artifacts: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def loader(dataset, seed=45):
    return DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


def load_data(root):
    train, val = OfficialCIFAR10(root, "train"), OfficialCIFAR10(root, "val")
    assert (len(train), len(val)) == (45000, 5000)
    assert not set(train.indices.tolist()) & set(val.indices.tolist())
    return train, val


def verified_model(checkpoint, root, device):
    model = VGG16BN().to(device)
    saved = load_checkpoint(checkpoint, model)
    provenance = json.loads((Path(root)/"provenance.json").read_text())
    config = saved["config"]
    if (config.get("dataset_source") != "official_cifar10"
            or config.get("split_sha256") != provenance["split_file_sha256"]
            or tuple(config.get("class_names", ())) != CLASS_NAMES):
        raise ValueError("Checkpoint must match official dataset source, split, and class ordering")
    return model, saved


def train(args):
    output = fresh_directory(Path(args.output_dir)/"training")
    torch.set_num_threads(4); seed_everything(42, True)
    device = torch.device(args.device)
    train_data, val = load_data(args.data_root)
    config = OfficialTrainConfig(str(Path(args.data_root).resolve()), str(output), device=args.device,
                                log_every=0, split_sha256=train_data.provenance["split_file_sha256"])
    (output/"config.json").write_text(json.dumps(asdict(config),indent=2),encoding="utf-8")
    model = VGG16BN().to(device)
    optimizer, scheduler = make_optimizer_scheduler(model, config)
    augmented = AugmentedDataset(train_data)
    history, best, started = [], -1., time.perf_counter()
    for epoch in range(1, config.max_epochs+1):
        synchronize(device); began=time.perf_counter()
        if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)
        rate = optimizer.param_groups[0]["lr"]
        tm=train_one_epoch(model, make_loader(augmented,config,training=True,epoch=epoch),optimizer,device)
        vm=evaluate_clean(model,make_loader(val,config,training=False,epoch=epoch),device)
        synchronize(device); scheduler.step()
        row={"epoch":epoch,"train_loss":tm.loss,"train_accuracy":tm.accuracy,"train_samples":tm.num_samples,
             "val_loss":vm.loss,"val_accuracy":vm.accuracy,"val_samples":vm.num_samples,
             "lr":rate,"next_lr":optimizer.param_groups[0]["lr"],"epoch_seconds":time.perf_counter()-began,
             "cuda_peak_allocated_mib":torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None}
        history.append(row)
        improved=vm.accuracy>best;best=max(best,vm.accuracy)
        for name in (("last.pt","best.pt") if improved else ("last.pt",)):
            save_checkpoint(output/name,model,optimizer,scheduler,config,epoch=epoch,best_accuracy=best,history=history)
        write_history(output,history)
        print(json.dumps(row),flush=True)
    runtime=time.perf_counter()-started
    reloaded, saved=verified_model(output/"best.pt",args.data_root,device)
    metrics=evaluate_clean(reloaded,loader(val),device)
    expected=saved["history"][-1]
    assert metrics.accuracy==expected["val_accuracy"]
    assert abs(metrics.loss-expected["val_loss"])<1e-7
    assert all(np.isfinite([r["train_loss"],r["val_loss"]]).all() for r in history)
    assert all(abs(r["lr"]-.1*(1+np.cos(np.pi*(r["epoch"]-1)/100))/2)<1e-12 for r in history)
    result={"dataset_source":"official_cifar10","class_names":CLASS_NAMES,"runtime_seconds":runtime,
            "best_epoch":saved["epoch"],"best_val_accuracy":best,"best_val_loss":metrics.loss,
            "best_numerator":round(metrics.accuracy*5000),"val_denominator":5000,
            "final_val_accuracy":history[-1]["val_accuracy"],"final_val_loss":history[-1]["val_loss"],
            "checkpoint_reload_metrics_match":True,"final_next_lr":history[-1]["next_lr"],
            "split_sha256":config.split_sha256,"best_checkpoint_sha256":sha256(output/"best.pt")}
    (output/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    (output/"dataset_provenance.json").write_text(json.dumps(train_data.provenance,indent=2),encoding="utf-8")
    training_plots(output,history)
    print("BASELINE_COMPLETE "+json.dumps(result),flush=True)


def training_plots(output,history):
    plt=plotting()
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for key,axis in zip(("accuracy","loss"),axes):
        for split,label in (("train","Training"),("val","Validation")):
            axis.plot([r["epoch"] for r in history],[r[f"{split}_{key}"] for r in history],label=label)
        axis.set(xlabel="Epoch",ylabel=key.capitalize());axis.legend();axis.grid(alpha=.2)
    fig.suptitle("Official CIFAR-10 | VGG16-BN | seed 42")
    save_fig(fig,output,"training_curves")


def plan():
    return [{"target":t,"size":s,"seed":42,"group":"main"} for t in range(10) for s in SIZES]+[
        {"target":0,"size":s,"seed":seed,"group":"repeat"} for s in (7,16) for seed in (43,44)]


def attack(args):
    output=fresh_directory(Path(args.output_dir)/"targeted")
    torch.set_num_threads(4); seed_everything(42,True)
    device=torch.device(args.device);checkpoint=Path(args.output_dir)/"training/best.pt"
    model,_=verified_model(checkpoint,args.data_root,device);freeze_classifier(model)
    before=model_state_snapshot(model); fingerprint=state_fingerprint(before); checkpoint_hash=sha256(checkpoint)
    training,validation=load_data(args.data_root)
    baseline=evaluate_clean(model,loader(validation),device)
    (output/"plan.json").write_text(json.dumps({"configurations":plan(),"new_runs":44,"reused_HW2_runs":0,
        "dataset_provenance":training.provenance,"checkpoint_sha256":checkpoint_hash},indent=2),encoding="utf-8")
    rows=[]; started=time.perf_counter();reference=None
    for number,spec in enumerate(plan(),1):
        target,size,seed=spec["target"],spec["size"],spec["seed"]
        case=fresh_directory(output/case_name(spec));location=(32-size,32-size)
        config={**spec,"dataset_source":"official_cifar10","data_root":str(Path(args.data_root).resolve()),
                "checkpoint":str(checkpoint.resolve()),"checkpoint_sha256":checkpoint_hash,
                "split_sha256":training.provenance["split_file_sha256"],"class_names":CLASS_NAMES,
                "target_class":target,"patch_size":size,"steps":500,"learning_rate":.05,"batch_size":128,
                "top":location[0],"left":location[1],"probe_seed":43,"probe_size":1024,
                "augmentation":None,"deterministic":True,"device":args.device}
        (case/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
        indices=np.flatnonzero(training.labels!=target).tolist()
        positions=torch.randperm(len(indices),generator=torch.Generator().manual_seed(43))[:1024].tolist()
        probe_ids=[indices[i] for i in positions]
        (case/"training_probe_indices.json").write_text(json.dumps(probe_ids),encoding="utf-8")
        probe=loader(Subset(training,probe_ids),44)
        initial=torch.rand(3,size,size,generator=torch.Generator().manual_seed(seed)).to(device)
        initial_loss=targeted_loss(model,probe,initial,target_class=target,location=location,device=device)
        seed_everything(seed,True)
        recorded=RecordedTrainingSubset(training,indices)
        batches=DataLoader(recorded,batch_size=128,shuffle=True,num_workers=0,
                           generator=torch.Generator().manual_seed(seed),pin_memory=device.type=="cuda")
        patch=nn.Parameter(initial.clone());snapshots={}
        def capture(row,value,optimizer):
            if row["step"] in (200,400): snapshots[row["step"]]=value.cpu()
            if row["step"]==500:
                torch.save({"step":500,"patch":value.cpu(),"random_patch":initial.cpu(),
                            "optimizer_state":copy.deepcopy(optimizer.state_dict()),"config":config,
                            "source_checkpoint_sha256":checkpoint_hash,"classifier_state_sha256":fingerprint},case/"patch.pt")
        print(f"RUN {number}/44 official {CLASS_NAMES[target]} size={size} seed={seed}",flush=True)
        synchronize(device);began=time.perf_counter()
        history=optimize_targeted_patch(model,batches,patch,target_class=target,location=location,steps=500,
                                        learning_rate=.05,device=device,log_every=0,on_step=capture)
        synchronize(device);seconds=time.perf_counter()-began
        write_csv(case/"optimization.csv",history)
        sequence=np.asarray(recorded.accessed,dtype=np.int64);np.save(case/"training_sample_sequence.npy",sequence)
        sequence_hash=hashlib.sha256(sequence.tobytes()).hexdigest()
        assert np.all(training.labels[sequence]!=target)
        assert all(r["training_sequence_sha256"]==sequence_hash for r in rows if r["target_class"]==target and r["seed"]==seed)
        final_loss=targeted_loss(model,probe,patch,target_class=target,location=location,device=device)
        diagnostics=[{"step":step,"probe_targeted_loss":targeted_loss(model,probe,value.to(device),
                     target_class=target,location=location,device=device)} for step,value in snapshots.items()]
        diagnostics.append({"step":500,"probe_targeted_loss":final_loss})
        (case/"probe_loss_checkpoints.json").write_text(json.dumps(diagnostics,indent=2),encoding="utf-8")
        evaluation,predictions=evaluate_targeted(model,loader(validation),patch,initial,target_class=target,location=location,device=device)
        assert evaluation["clean_correct"]==round(baseline.accuracy*5000)
        if reference is None: reference=[r["clean_prediction"] for r in predictions]
        assert [r["clean_prediction"] for r in predictions]==reference
        assert [r["true_label"] for r in predictions]==validation.labels.tolist()
        write_csv(case/"validation_predictions.csv",predictions)
        assert_model_unchanged(model,before)
        row={"target_class":target,"target_name":CLASS_NAMES[target],"patch_size":size,"seed":seed,"group":spec["group"],
             "numerator":evaluation["learned"].numerator,"denominator":evaluation["learned"].denominator,
             "targeted_asr":evaluation["learned"].asr,"random_numerator":evaluation["random"].numerator,
             "random_asr":evaluation["random"].asr,"initial_probe_targeted_loss":initial_loss,
             "final_probe_targeted_loss":final_loss,"optimization_seconds":seconds,"training_sequence_sha256":sequence_hash,
             "gradient_l2_min":min(r["gradient_l2"] for r in history),"gradient_l2_max":max(r["gradient_l2"] for r in history),
             "nonzero_gradient_steps":sum(r["gradient_l2"]>0 for r in history),
             "all_updates_bounded":all(0<=r["patch_min"]<=r["patch_max"]<=1 for r in history),
             **patch_statistics(patch),"classifier_state_unchanged":True,"model_checkpoint_sha256":checkpoint_hash,
             "patch_file_sha256":sha256(case/"patch.pt"),"dataset_source":"official_cifar10"}
        (case/"summary.json").write_text(json.dumps(row,indent=2),encoding="utf-8")
        rows.append(row);write_csv(output/"all_results.csv",rows)
        print("DONE "+json.dumps(row),flush=True)
    assert sha256(checkpoint)==checkpoint_hash
    summary={"results":rows,"clean_accuracy":baseline.accuracy,"clean_correct":round(baseline.accuracy*5000),
             "classifier_state_sha256_before":fingerprint,"classifier_state_sha256_after":assert_model_unchanged(model,before),
             "dataset_source":"official_cifar10","wall_seconds":time.perf_counter()-started,"new_runs":44,"reused_runs":0}
    (output/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")


def plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype":42,"ps.fonttype":42,"font.size":10})
    return plt


def save_fig(fig,path,name):
    fig.savefig(path/f"{name}.pdf",bbox_inches="tight")
    fig.savefig(path/f"{name}.png",dpi=300,bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def report(args):
    root=Path(args.output_dir);output=fresh_directory(root/"report");attack_dir=root/"targeted"
    summary=json.loads((attack_dir/"summary.json").read_text());rows=summary["results"]
    training=json.loads((root/"training/summary.json").read_text())
    torch.set_num_threads(4);seed_everything(42,True)
    model,_=verified_model(root/"training/best.pt",args.data_root,args.device);freeze_classifier(model)
    before=model_state_snapshot(model);val=OfficialCIFAR10(args.data_root,"val");audits=[]
    for r in rows:
        spec={"target":r["target_class"],"size":r["patch_size"],"seed":r["seed"]};case=attack_dir/case_name(spec)
        assert sha256(case/"patch.pt")==r["patch_file_sha256"]
        saved=torch.load(case/"patch.pt",weights_only=True,map_location="cpu")
        assert saved["source_checkpoint_sha256"]==training["best_checkpoint_sha256"]
        assert int(next(iter(saved["optimizer_state"]["state"].values()))["step"])==500
        ev,records=evaluate_targeted(model,loader(val),saved["patch"].to(args.device),saved["random_patch"].to(args.device),
                                    target_class=spec["target"],location=(32-spec["size"],32-spec["size"]),device=args.device)
        old=pd.read_csv(case/"validation_predictions.csv")
        for field in ("true_label","clean_prediction","patched_prediction","random_prediction"):
            assert old[field].tolist()==[v[field] for v in records]
        assert (ev["learned"].numerator,ev["learned"].denominator,ev["random"].numerator)==(r["numerator"],r["denominator"],r["random_numerator"])
        assert_model_unchanged(model,before)
        audits.append({**spec,"all_5000_predictions_match":True,"exact_counts_match":True,"classifier_unchanged":True})
    (output/"reload_audit.json").write_text(json.dumps(audits,indent=2),encoding="utf-8")
    plt=plotting();df=pd.DataFrame(rows);main=df[df.group=="main"]
    matrices=[main.pivot(index="target_class",columns="patch_size",values=field).reindex(columns=SIZES).to_numpy()*100
              for field in ("targeted_asr","random_asr")]
    fig,axes=plt.subplots(1,2,figsize=(11,7),constrained_layout=True)
    for axis,matrix,title in zip(axes,matrices,("Optimized","Matched random control")):
        im=axis.imshow(matrix,vmin=0,vmax=100,cmap="viridis",aspect="auto")
        axis.set(xticks=range(4),xticklabels=[f"{s}x{s}" for s in SIZES],yticks=range(10),yticklabels=CLASS_NAMES,title=title,xlabel="Patch size")
        for t in range(10):
            for j in range(4):axis.text(j,t,f"{matrix[t,j]:.2f}",ha="center",va="center",color="black" if matrix[t,j]>55 else "white",fontsize=9)
    fig.colorbar(im,ax=axes,label="Targeted ASR (%)",shrink=.85)
    fig.suptitle("OFFICIAL CIFAR-10 validation | new VGG | seed 42 | 500 steps")
    save_fig(fig,output,"target_size_heatmap")
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for axis,size in zip(axes.flat,SIZES):
        block=main[main.patch_size==size].sort_values("target_class");x=np.arange(10)
        axis.bar(x-.18,100*block.targeted_asr,.36,label="Optimized");axis.bar(x+.18,100*block.random_asr,.36,label="Random")
        axis.set(title=f"{size}x{size}",xticks=x,xticklabels=CLASS_NAMES,ylabel="Targeted ASR (%)")
        axis.tick_params(axis="x",labelrotation=45);axis.legend(fontsize=8)
    save_fig(fig,output,"per_class_comparison")
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True);repeats=[]
    for axis,size in zip(axes,(7,16)):
        block=df[(df.target_class==0)&(df.patch_size==size)].sort_values("seed")
        for field,label in (("targeted_asr","Optimized"),("random_asr","Random")):axis.plot(block.seed,100*block[field],"o-",label=label)
        axis.set(title=f"Official airplane {size}x{size}",xticks=(42,43,44),xlabel="Seed: initialization and batch order",ylabel="Targeted ASR (%)")
        axis.legend();axis.grid(alpha=.2)
        repeats.append({"size":size,"seeds":block.seed.tolist(),"numerators":block.numerator.tolist(),
                        "denominators":block.denominator.tolist(),"asr_percent":(100*block.targeted_asr).tolist(),
                        "mean_percent":100*block.targeted_asr.mean(),"sample_std_pp":100*block.targeted_asr.std(ddof=1)})
    save_fig(fig,output,"repeatability")
    fig,axes=plt.subplots(10,4,figsize=(7,14),constrained_layout=True)
    for t in range(10):
        for j,size in enumerate(SIZES):
            p=torch.load(attack_dir/case_name({"target":t,"size":size,"seed":42})/"patch.pt",weights_only=True,map_location="cpu")["patch"]
            axes[t,j].imshow(p.permute(1,2,0),interpolation="nearest");axes[t,j].set_xticks([]);axes[t,j].set_yticks([])
            if t==0:axes[t,j].set_title(f"{size}x{size}")
            if j==0:axes[t,j].set_ylabel(CLASS_NAMES[t])
    fig.suptitle("Official CIFAR-10 learned patches; tiles enlarged separately")
    save_fig(fig,output,"patch_gallery")
    table=[]
    for t,name in enumerate(CLASS_NAMES):
        b=main[main.target_class==t].set_index("patch_size")
        table.append("| "+name+" | "+" | ".join(f'{int(b.loc[s,"numerator"])}/{int(b.loc[s,"denominator"])} ({100*b.loc[s,"targeted_asr"]:.2f}%)' for s in SIZES)+" |")
    macro=main.groupby("patch_size")[["targeted_asr","random_asr"]].mean()
    macro.to_csv(output/"macro_by_size.csv");df.to_csv(output/"exact_results.csv",index=False)
    (output/"repeatability.json").write_text(json.dumps(repeats,indent=2),encoding="utf-8")
    text=f'''# Official CIFAR-10 targeted universal patch experiments

These NEW results use a fresh Toronto/torchvision CIFAR-10 download, official batches.meta class names, and a saved seed-42 PCG64 stratified split of the official 50,000 training images: 45,000 training (4,500/class) and 5,000 validation (500/class). The official test partition was never instantiated or used. Historical HW2 models, patches, and metrics were not reused.

VGG16-BN was randomly initialized and trained for 100 epochs using the existing architecture and internal RGB normalization, SGD (LR 0.1, momentum 0.9, weight decay 0.0005), cosine annealing, batch size 128, seed 42, random crop/padding 4 and horizontal flip. Best validation accuracy was {100*training['best_val_accuracy']:.2f}% ({training['best_numerator']}/5000) at epoch {training['best_epoch']}; final accuracy {100*training['final_val_accuracy']:.2f}%. Training runtime was {training['runtime_seconds']:.2f} s. Reload reproduced saved validation loss and accuracy.

All 40 target/size pairs used fresh universal RGB patches, 500 Adam updates, LR 0.05, batch size 128, seed 42, fixed bottom-right placement, and projection to [0,1]. The model was frozen in evaluation mode. Patch optimization used non-target labeled training images only, without augmentation. Controls used the identical unoptimized random initialization at the same size/location. Targeted ASR conditions on clean-correct validation images whose true label is not the target; exact counts follow.

| Target | 3x3 | 5x5 | 7x7 | 16x16 |
|---|---|---|---|---|
{chr(10).join(table)}

Target-macro mean optimized ASRs (%) by increasing size: {[round(v,4) for v in 100*macro.targeted_asr]}; matched-random means: {[round(v,4) for v in 100*macro.random_asr]}. Individual target differences and any non-monotonic size effects are descriptive observations, not evidence for semantic or texture-based causal explanations.

Prespecified repeatability checks cover official airplane sizes 7 and 16 with seeds 43/44 in addition to 42. Seeds vary both patch initialization and training batch order. Results: {json.dumps(repeats)}.

All 44 saved patch reloads reproduced every validation prediction and exact ASR count. Classifier parameters and buffers remained exactly unchanged; patch bounds, finite losses/gradients, and optimizer step counts were checked. All configs retain dataset/split/checkpoint fingerprints and actual training row sequences. A fixed 500-step budget does not establish convergence for every case. Limits include one classifier, one validation split, one placement, mostly one seed, and no physical or transfer evaluation. The same validation images recur across configurations; they are not independent additional datasets. Official results must be kept separate from HW2 historical results, whose class-name annotations require separate auditing.
'''
    (output/"experiment_summary_en.md").write_text(text,encoding="utf-8")
    print("REPORT_COMPLETE "+json.dumps({"macro":macro.reset_index().to_dict(orient="records"),"repeats":repeats}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","train","attack","report"))
    parser.add_argument("--data-root",required=True)
    parser.add_argument("--output-dir",required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=parser.parse_args()
    if args.phase=="prepare":
        print(json.dumps(prepare_dataset(args.data_root),indent=2))
    else:
        globals()[args.phase](args)


if __name__=="__main__":main()
