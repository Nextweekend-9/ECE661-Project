"""Validate publication plot data, encodings, and artifact manifests."""
import csv
import hashlib
import json
import shutil
from pathlib import Path
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest

from scripts import consolidate_final_results as c
from scripts import plot_publication_figures as p


@pytest.fixture(scope="module")
def data():
    return p.figure_data()


def independent_matrix(experiment,model,metric):
    rows=[]
    with (p.ROOT/"final_results/consolidated/all_test_results.csv").open(encoding="utf-8",newline="") as f:
        for r in csv.DictReader(f):
            if r["experiment"]==experiment and r["evaluated_model"]==model:rows.append(r)
    output=[]
    for size in p.SIZES:
        line=[]
        for target in range(10):
            group=[r for r in rows if int(r["patch_size"])==size and int(r["target_class"])==target]
            values=[]
            for r in group:
                eligible=int(r["eligible"]);learned=100*int(r["learned_successes"])/eligible;random=100*int(r["random_successes"])/eligible
                values.append(learned if metric=="learned_asr_pct" else learned-random)
            line.append(sum(values)/len(values))
        output.append(line)
    return np.array(output)


@pytest.mark.parametrize("experiment,model",[("resnet_targeted","ResNet-18"),("vgg_targeted","VGG16-BN"),("transfer_targeted","DenseNet-BC"),("transfer_targeted","VGG16-BN")])
@pytest.mark.parametrize("metric",["learned_asr_pct","gap_pp"])
def test_heatmap_values_match_integer_counts(data,experiment,model,metric):
    matrix=p.target_matrix(data,experiment,model,metric)
    assert matrix.shape==(4,10)
    assert np.allclose(matrix,independent_matrix(experiment,model,metric),rtol=0,atol=1e-10)


def test_heatmaps_use_common_class_and_size_order_and_scales(data):
    assert p.CLASSES==c.CLASS_NAMES and p.SIZES==(3,5,7,16)
    for name,limits in (("figure_03_targeted_whitebox_asr",(0,100)),("figure_04_targeted_whitebox_gap",(-100,100)),("figure_07_targeted_transfer_gap",(-100,100))):
        fig=p.render(name,data)
        for ax in fig.axes[:2]:
            image=ax.images[0]
            assert image.get_clim()==limits
            assert [x.get_text() for x in ax.get_xticklabels()]==list(c.CLASS_NAMES)
            assert [x.get_text() for x in ax.get_yticklabels()]==[f"{s}x{s}" for s in p.SIZES]
        plt.close(fig)


def test_uneven_vgg_seed_coverage_has_no_size_seed_uncertainty(data):
    for row in data["attack_summary"]:
        if row["experiment"]!="vgg_targeted":continue
        assert row["learned_seed_sd_pp"] is None and row["learned_seed_range_pp"] is None
        for cls in row["per_target_class"]:
            expected=[42,43,44] if cls["target_class"]==0 and row["patch_size"] in (7,16) else [42]
            assert cls["seeds"]==expected
            assert (cls["learned_asr_pct"]["sample_sd"] is not None)==(len(expected)>1)


def test_targeted_line_points_are_equal_class_means(data):
    fig=p.render("figure_02_targeted_whitebox",data)
    for ax,exp,model in zip(fig.axes,("resnet_targeted","vgg_targeted"),("ResNet-18","VGG16-BN")):
        for line,metric in zip(ax.lines,("learned_asr_pct","random_asr_pct")):
            expected=[p.select(data,exp,model,size)[metric] for size in p.SIZES]
            assert list(line.get_xdata())==list(p.SIZES)
            assert np.allclose(line.get_ydata(),expected)
        assert ax.lines[0].get_linestyle()=="-" and ax.lines[1].get_linestyle()=="--"
        assert ax.get_ylabel()=="ASR (%)"
    plt.close(fig)


def test_placement_points_and_shared_controls(data):
    rows=data["placement_summary"];assert len(rows)==8
    for size in (7,16):
        for ev in ("fixed_bottom_right","held_out_top_left"):
            paired=[r for r in rows if r["patch_size"]==size and r["placement_evaluation"]==ev]
            assert len(paired)==2 and paired[0]["random_asr_pct"]==paired[1]["random_asr_pct"]
            for row in paired:
                assert len(row["size_level_seed_values"])==3
                values=[x["gap_pp"] for x in row["size_level_seed_values"]]
                assert row["gap_seed_min_pp"]==min(values) and row["gap_seed_max_pp"]==max(values)
    fig=p.render("figure_08_placement",data)
    assert len(fig.axes)==2 and all(len(ax.patches)==4 for ax in fig.axes)
    plt.close(fig)


def test_validation_comparison_units_and_matched_coverage(data):
    points=data["validation_points"]
    assert len(points)==464
    assert all(x["gap_val"] is not None and x["gap_test"] is not None for x in points)
    assert sum(x["attack_type"]=="targeted" for x in points)==404
    fig=p.render("figure_09_validation_test",data)
    assert len(fig.axes)==4
    assert all("(%)" in fig.axes[i].get_xlabel() for i in (0,2))
    assert all("(pp)" in fig.axes[i].get_xlabel() for i in (1,3))
    plt.close(fig)


def test_repeated_data_and_manifest_outputs():
    first=p.figure_data();second=p.figure_data();assert first==second
    output=p.ROOT/"results"/("publication-test-"+uuid4().hex);output.mkdir()
    try:
        manifest=p.build(output)
        assert len(manifest["figures"])==9 and manifest["skipped"][0]["status"]=="NOT VERIFIED"
        assert manifest["plot_data_sha256"]==hashlib.sha256(json.dumps(first,sort_keys=True,separators=(",", ":")).encode()).hexdigest()
        for entry in manifest["figures"]:
            assert len(entry["files"])==2 and entry["uncertainty"] and entry["aggregation"] and entry["units"]
            for rel,digest in entry["input_sha256"].items():assert hashlib.sha256((p.ROOT/rel).read_bytes()).hexdigest()==digest
            for file,digest in entry["output_sha256"].items():assert hashlib.sha256((output/file).read_bytes()).hexdigest()==digest
            png=next(file for file in entry["files"] if file.endswith(".png"))
            with Image.open(output/png) as image:
                assert image.info["dpi"][0]==pytest.approx(300,abs=.1)
            pdf=next(file for file in entry["files"] if file.endswith(".pdf"))
            assert (output/pdf).read_bytes().startswith(b"%PDF")
        assert (output/"README.md").exists() and (output/"figure_captions.md").exists()
    finally:shutil.rmtree(output)

@pytest.mark.parametrize("name,specs",[
    ("figure_01_resnet_untargeted",[("resnet_untargeted","ResNet-18")]),
    ("figure_05_untargeted_transfer",[("resnet_untargeted","ResNet-18"),("transfer_untargeted","DenseNet-BC"),("transfer_untargeted","VGG16-BN")]),
    ("figure_06_targeted_transfer",[("resnet_targeted","ResNet-18"),("transfer_targeted","DenseNet-BC"),("transfer_targeted","VGG16-BN")]),
])
def test_all_transfer_and_untargeted_line_points(data,name,specs):
    fig=p.render(name,data)
    for ax,(experiment,model) in zip(fig.axes,specs):
        for line,metric in zip(ax.lines,("learned_asr_pct","random_asr_pct")):
            assert np.allclose(line.get_ydata(),[p.select(data,experiment,model,size)[metric] for size in p.SIZES])
            assert line.get_color()==p.COLORS[model]
        assert ax.get_xlabel()=="Patch side (pixels)" and ax.get_ylabel()=="ASR (%)"
    plt.close(fig)


def test_placement_rendered_bar_values(data):
    fig=p.render("figure_08_placement",data)
    for ax,size in zip(fig.axes,(7,16)):
        expected=[]
        for ev in ("fixed_bottom_right","held_out_top_left"):
            for train in ("fixed_bottom_right","random_bottom_right_training_region"):
                expected.append(next(r["gap_pp"] for r in data["placement_summary"] if r["patch_size"]==size and r["placement_evaluation"]==ev and r["placement_training"]==train))
        assert np.allclose([bar.get_height() for bar in ax.patches],expected)
        assert "(pp)" in ax.get_ylabel()
    plt.close(fig)


def test_size_seed_ranges_match_individual_values(data):
    for r in data["attack_summary"]:
        if r["experiment"] not in ("resnet_untargeted","transfer_untargeted"):continue
        for field,prefix in (("learned_asr_pct","learned"),("random_asr_pct","random")):
            vals=[x[field] for x in r["size_level_seed_values"]]
            assert len(vals)==3
            assert r[prefix+"_seed_min_pct"]==min(vals) and r[prefix+"_seed_max_pct"]==max(vals)


def test_validation_scatter_draws_every_matched_point(data):
    from collections import Counter
    fig=p.render("figure_09_validation_test",data)
    for i,attack in enumerate(("untargeted","targeted")):
        for j,metric in enumerate(("learned","gap")):
            expected=Counter((round(x[metric+"_val"],9),round(x[metric+"_test"],9)) for x in data["validation_points"] if x["attack_type"]==attack and x[metric+"_val"] is not None)
            actual=Counter((round(float(x),9),round(float(y),9)) for scatter in fig.axes[2*i+j].collections for x,y in scatter.get_offsets())
            assert actual==expected
    plt.close(fig)


@pytest.mark.parametrize("name,metric,specs",[
    ("figure_03_targeted_whitebox_asr","learned_asr_pct",[("resnet_targeted","ResNet-18"),("vgg_targeted","VGG16-BN")]),
    ("figure_04_targeted_whitebox_gap","gap_pp",[("resnet_targeted","ResNet-18"),("vgg_targeted","VGG16-BN")]),
    ("figure_07_targeted_transfer_gap","gap_pp",[("transfer_targeted","DenseNet-BC"),("transfer_targeted","VGG16-BN")]),
])
def test_rendered_heatmap_cells_match_all_raw_counts(data,name,metric,specs):
    fig=p.render(name,data)
    for ax,(experiment,model) in zip(fig.axes,specs):
        assert np.allclose(np.asarray(ax.images[0].get_array()),independent_matrix(experiment,model,metric),rtol=0,atol=1e-10)
    plt.close(fig)
