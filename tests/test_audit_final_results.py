"""Independent checks for the final-test artifact audit."""
import hashlib
import json

import pytest

from scripts import audit_final_results as audit
from scripts import consolidate_final_results as c


@pytest.fixture(scope="module")
def report():
    return audit.run_audit()


def test_all_consolidated_source_hashes_and_products_match():
    hashes=audit.source_integrity()
    assert len(hashes)==6
    recorded=json.loads((audit.ROOT/"final_results/consolidated/summary.json").read_text(encoding="utf-8"))["input_csv_sha256"]
    assert hashes==recorded


def test_prediction_records_reproduce_all_available_counts(report):
    assert report["prediction_record_checks"]=={"PASS":576,"NOT VERIFIED":0}
    assert report["validation_comparison_pairs"]=={"transfer_untargeted":24,"transfer_targeted":240,"placement":24,"resnet_untargeted":12,"resnet_targeted":120,"vgg_targeted":44,"whitebox_validation_sources_verified":176}


def test_original_figures_have_individual_explicit_status(report):
    items=report["original_figures"]
    assert len(items)==21 and len({x["path"] for x in items})==21
    assert set(x["status"] for x in items)<= {"PASS","FAIL","NOT VERIFIED"}
    assert sum(report["figure_counts"].values())==21
    for item in items:
        assert item["reason"] and hashlib.sha256((audit.ROOT/item["path"]).read_bytes()).hexdigest()==item["sha256"]


def test_historical_heatmap_clipping_is_reported(report):
    failures=[x for x in report["original_figures"] if x["status"]=="FAIL"]
    assert len(failures)==1 and failures[0]["path"].endswith("transfer/targeted/targeted_gap_heatmap.png")
    cells=report["negative_heatmap_cells"]
    assert len(cells)==4
    assert all(x["gap_pp"]<0 and x["model"]=="vgg" for x in cells)


def test_example_components_and_unavailable_predictions(report):
    cases=report["example_component_checks"]
    assert len(cases)==3
    for item in cases:
        assert item["prediction_status"] == ("PASS" if "/vgg/" in item["figure"] else "NOT VERIFIED")
        if item["patch_status"]=="PASS": assert max(item["patch_max_rgb_errors_8bit"]) < 1.01
        if item["true_label_status"]=="PASS": assert item["test_true_labels"]==[2,3]


def test_report_comparison_and_conclusions_are_evidence_backed(report):
    assert report["report_comparison"]["displayed_values_checked"]==108
    assert report["report_comparison"]["mismatches"]==[]
    assert len(report["conclusion_evidence"]["vgg_untargeted_transfer_7x7_seed_gap_pp"])==3
    assert all(x["count"] in (24,240) for x in report["conclusion_evidence"]["test_minus_validation_gap_pp"].values())
    assert "ai_assistance" not in report
    record=json.loads((audit.ROOT/"final_results/audit/audit_results.json").read_text(encoding="utf-8"))
    assert record["responsible_scientific_review"]["status"]=="COMPLETED"
    assert record["responsible_scientific_review"]["reviewer"]=="Felix Xu"


def test_audit_does_not_change_original_files():
    directories=[(audit.ROOT/p).parent for p in c.SOURCES.values()]+[audit.ROOT/"final_results/consolidated"]
    def fingerprint():
        return {p.relative_to(audit.ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for d in directories for p in d.rglob("*") if p.is_file()}
    before=fingerprint();audit.run_audit();assert fingerprint()==before


def test_run_json_and_receiver_subsets(report):
    assert report["run_json_checks"]=={"files":30,"rows":576}
    overlap=report["clean_correct_subset_overlap"]
    assert overlap["both_clean_correct"]+overlap["densenet_only"]==overlap["densenet_clean_correct"]
    assert overlap["both_clean_correct"]+overlap["vgg_only"]==overlap["vgg_clean_correct"]
    assert overlap["densenet_only"]>0 and overlap["vgg_only"]>0
    assert report["protected_files_unchanged_during_audit"]
