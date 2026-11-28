"""Tests for count-based consolidation of the six final-test sources."""
import copy
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import shutil
from uuid import uuid4
import sys
from collections import Counter

import pytest

from scripts import consolidate_final_results as c


@pytest.fixture
def work_dir():
    path = c.ROOT / "results" / ("consolidation-test-" + uuid4().hex)
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path)


@pytest.fixture(scope="module")
def data():
    return c.load_rows()


@pytest.fixture(scope="module")
def aggregates(data):
    return c.summarize(data[0])


def original_hashes():
    roots = {(c.ROOT / path).parent for path in c.SOURCES.values()}
    return {p.relative_to(c.ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for root in roots for p in root.rglob("*") if p.is_file()}


def test_source_counts_hashes_and_test_only(data):
    rows, hashes = data
    assert Counter(r["experiment"] for r in rows) == Counter(c.EXPECTED_COUNTS)
    assert len(rows) == 464
    assert all(r["split"] == "test" and r["total_images"] == 10000 for r in rows)
    assert set(hashes) == set(c.SOURCES.values())
    for path, digest in hashes.items():
        assert hashlib.sha256((c.ROOT / path).read_bytes()).hexdigest() == digest


def test_coverage_rejects_missing_and_duplicate(data):
    rows = data[0]
    c.validate_coverage(rows)
    with pytest.raises(ValueError): c.validate_coverage(rows[:-1])
    duplicate = copy.deepcopy(rows)
    duplicate[-1] = duplicate[0]
    with pytest.raises(ValueError): c.validate_coverage(duplicate)


def test_all_counts_rates_and_receiver_denominators(data):
    rows = data[0]
    clean = {}
    eligible = {}
    for r in rows:
        assert 0 <= r["learned_successes"] <= r["eligible"] <= r["clean_correct"] <= r["total_images"]
        assert 0 <= r["random_successes"] <= r["eligible"]
        assert r["clean_accuracy_pct"] == 100*r["clean_correct"]/r["total_images"]
        assert r["learned_asr_pct"] == 100*r["learned_successes"]/r["eligible"]
        assert r["random_asr_pct"] == 100*r["random_successes"]/r["eligible"]
        assert r["gap_pp"] == r["learned_asr_pct"] - r["random_asr_pct"]
        assert 0 <= r["learned_asr_pct"] <= 100 and 0 <= r["random_asr_pct"] <= 100
        clean.setdefault(r["evaluated_model"], set()).add(r["clean_correct"])
        if r["attack_type"] == "untargeted": assert r["eligible"] == r["clean_correct"]
        else: eligible.setdefault((r["evaluated_model"],r["target_class"]), set()).add(r["eligible"])
    assert all(len(x)==1 for x in clean.values())
    assert all(len(x)==1 for x in eligible.values())
    assert clean["DenseNet-BC"] != clean["VGG16-BN"]


def test_stored_precision_and_units_are_checked(data):
    source = c.ROOT / c.SOURCES["transfer_untargeted"]
    with source.open(newline="",encoding="utf-8") as f: raw = next(csv.DictReader(f))
    c.normalize("transfer_untargeted", raw, str(source))
    raw["learned_asr"] = str(float(raw["learned_asr"])*100)
    with pytest.raises(ValueError, match="stored"): c.normalize("transfer_untargeted", raw, str(source))
    with pytest.raises(ValueError, match="Invalid successes"):
        bad = dict(raw, learned_successes="10001")
        c.normalize("transfer_untargeted", bad, str(source))


def test_unbalanced_target_seed_aggregation_is_class_equal(data):
    group = [copy.deepcopy(r) for r in data[0] if r["experiment"] == "vgg_targeted" and r["patch_size"] == 7]
    for r in group:
        r["learned_asr_pct"] = 100.0 if r["target_class"] == 0 else 0.0
        r["random_asr_pct"] = 0.0
        r["gap_pp"] = r["learned_asr_pct"]
    summary = c.summarize_group(group)
    assert summary["learned_asr_pct"] == 10.0
    assert summary["learned_asr_pct"] != sum(r["learned_asr_pct"] for r in group)/len(group)
    assert summary["learned_class_sd_pp"] == pytest.approx(math.sqrt(1000))
    assert summary["learned_seed_sd_pp"] is None
    assert summary["learned_seed_range_pp"] is None


def test_vgg_real_seed_coverage_and_single_seed_nulls(aggregates):
    attack, _ = aggregates
    vgg = [s for s in attack if s["experiment"] == "vgg_targeted"]
    assert len(vgg) == 4
    for size in vgg:
        assert size["learned_seed_sd_pp"] is None
        assert size["gap_seed_range_pp"] is None
        for target in size["per_target_class"]:
            repeats = target["target_class"] == 0 and size["patch_size"] in (7,16)
            assert target["seeds"] == ([42,43,44] if repeats else [42])
            for metric in ("learned_asr_pct", "random_asr_pct", "gap_pp"):
                assert (target[metric]["sample_sd"] is not None) == repeats
                assert (target[metric]["range"] is not None) == repeats


def test_placement_arms_conditions_and_shared_control(data, aggregates):
    rows = [r for r in data[0] if r["experiment"] == "placement"]
    assert len(rows) == 24 and len(aggregates[1]) == 8
    assert {r["placement_training"] for r in rows} == {"fixed_bottom_right", "random_bottom_right_training_region"}
    assert {r["placement_evaluation"] for r in rows} == {"fixed_bottom_right", "held_out_top_left"}
    for size in (7,16):
        for seed in (42,43,44):
            for position in ("fixed_bottom_right", "held_out_top_left"):
                pair = [r for r in rows if (r["patch_size"], r["patch_seed"], r["placement_evaluation"]) == (size,seed,position)]
                assert len(pair) == 2
                assert len({(r["random_successes"], r["eligible"]) for r in pair}) == 1
    changed = copy.deepcopy(data[0])
    row = next(r for r in changed if r["experiment"] == "placement")
    row["random_successes"] += 1
    with pytest.raises(ValueError, match="shared control"): c.validate_coverage(changed)


def test_csv_json_consistency_and_source_counts():
    products = c.generate()
    summary = json.loads(products["summary.json"])
    for filename, name, count in (("attack_summary.csv", "attack_summary", 28),("placement_summary.csv", "placement_summary", 8)):
        csv_rows = list(csv.DictReader(io.StringIO(products[filename])))
        assert len(csv_rows) == len(summary[name]) == count
        for row, entry in zip(csv_rows, summary[name]):
            for field in c.SUMMARY_FIELDS:
                value = entry[field]
                if value is None: assert row[field] == ""
                elif isinstance(value, (dict,list)): assert json.loads(row[field]) == value
                elif isinstance(value, float): assert float(row[field]) == value
                else: assert row[field] == str(value)
    assert len(list(csv.DictReader(io.StringIO(products["all_test_results.csv"])))) == 464
    assert summary["source_test_record_counts"] == c.EXPECTED_COUNTS


def test_owner_review_is_bound_to_exact_statistical_content():
    stored = json.loads((c.ROOT / "final_results/consolidated/summary.json").read_text(encoding="utf-8"))
    review = stored["human_review"]
    assert review["reviewer"] == "Felix Xu" and review["status"] == "COMPLETED"
    assert json.loads(c.generate(review=review)["summary.json"]) == stored
    assert "human_review" not in json.loads(c.generate()["summary.json"])
    changed = dict(review, content_sha256="0" * 64)
    assert "human_review" not in json.loads(c.generate(review=changed)["summary.json"])


def test_existing_review_survives_regeneration_but_new_output_is_unreviewed(work_dir):
    products = c.generate()
    for name, content in products.items():
        (work_dir / name).write_text(content, encoding="utf-8", newline="")
    summary_path = work_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "human_review" not in summary
    stored = json.loads((c.ROOT / "final_results/consolidated/summary.json").read_text(encoding="utf-8"))
    summary["human_review"] = stored["human_review"]
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="")
    subprocess.run([sys.executable, "-m", "scripts.consolidate_final_results", "--output", str(work_dir)], cwd=c.ROOT, check=True, capture_output=True, text=True)
    assert json.loads(summary_path.read_text(encoding="utf-8"))["human_review"] == stored["human_review"]


def test_all_six_reports_checked_and_reported(aggregates):
    result = c.compare_reports(c.ROOT, *aggregates)
    assert result["displayed_values_checked"] == 108
    assert result["mismatches"] == []


def test_report_disagreement_is_reported_not_hidden(work_dir, aggregates):
    for source in c.SOURCES.values():
        path = (work_dir / source).with_name("final_test_summary.md")
        path.parent.mkdir(parents=True, exist_ok=True)
        original = (c.ROOT / source).with_name("final_test_summary.md").read_text(encoding="utf-8-sig")
        if source == c.SOURCES["resnet_untargeted"]: original = original.replace("3x3: 0.42%", "3x3: 9.42%")
        path.write_text(original,encoding="utf-8")
    mismatches = c.compare_reports(work_dir, *aggregates)["mismatches"]
    assert len(mismatches) == 1 and mismatches[0]["experiment"] == "resnet_untargeted"


def test_repeatable_cli_and_original_files_unchanged(work_dir):
    before = original_hashes()
    command = [sys.executable, "-m", "scripts.consolidate_final_results", "--output", str(work_dir)]
    subprocess.run(command, cwd=c.ROOT, check=True, capture_output=True, text=True)
    first = {p.name: p.read_bytes() for p in work_dir.iterdir() if p.is_file()}
    subprocess.run(command, cwd=c.ROOT, check=True, capture_output=True, text=True)
    assert first == {p.name: p.read_bytes() for p in work_dir.iterdir() if p.is_file()}
    assert before == original_hashes()


def test_script_refuses_output_inside_experiment_directories():
    before = original_hashes()
    command = [sys.executable, "-m", "scripts.consolidate_final_results", "--output", "final_results/vgg/targeted"]
    result = subprocess.run(command, cwd=c.ROOT, capture_output=True, text=True)
    assert result.returncode != 0
    assert "must not be inside" in result.stderr
    assert before == original_hashes()


def test_script_refuses_unrecognized_existing_output(work_dir):
    existing = work_dir / "all_test_results.csv"
    existing.write_text("keep this", encoding="utf-8")
    command = [sys.executable, "-m", "scripts.consolidate_final_results", "--output", str(work_dir)]
    result = subprocess.run(command, cwd=c.ROOT, capture_output=True, text=True)
    assert result.returncode != 0
    assert existing.read_text(encoding="utf-8") == "keep this"
