"""Consolidate official CIFAR-10 final-test CSVs without model inference."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
SIZES = (3, 5, 7, 16)
SEEDS = (42, 43, 44)
CLASS_NAMES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
SOURCES = {
    "resnet_untargeted": "final_results/resnet/untargeted/results.csv",
    "resnet_targeted": "final_results/resnet/targeted/results.csv",
    "vgg_targeted": "final_results/vgg/targeted/results.csv",
    "transfer_untargeted": "final_results/transfer/untargeted/results.csv",
    "transfer_targeted": "final_results/transfer/targeted/results.csv",
    "placement": "final_results/placement/results.csv",
}
EXPECTED_COUNTS = dict(zip(SOURCES, (12, 120, 44, 24, 240, 24)))
ROW_FIELDS = ("experiment", "attack_type", "source_model", "evaluated_model", "split", "patch_size", "target_class", "patch_seed", "placement_training", "placement_evaluation", "total_images", "clean_correct", "clean_accuracy_pct", "eligible", "learned_successes", "random_successes", "learned_asr_pct", "random_asr_pct", "gap_pp", "source_file")
SUMMARY_FIELDS = ("experiment", "attack_type", "source_model", "evaluated_model", "patch_size", "placement_training", "placement_evaluation", "configurations", "target_classes", "seed_coverage", "learned_asr_pct", "random_asr_pct", "gap_pp", "learned_class_sd_pp", "random_class_sd_pp", "gap_class_sd_pp", "learned_seed_sd_pp", "random_seed_sd_pp", "gap_seed_sd_pp", "learned_seed_min_pct", "learned_seed_max_pct", "random_seed_min_pct", "random_seed_max_pct", "gap_seed_min_pp", "gap_seed_max_pp", "learned_seed_range_pp", "random_seed_range_pp", "gap_seed_range_pp")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_stored(value, expected, scale, context):
    # Source transfer and placement rates are fractions rounded to six decimals.
    decimal = value.lower().split("e")[0]
    digits = len(decimal.split(".")[1]) if "." in decimal else 0
    tolerance = scale * (0.5 * 10 ** (-digits)) + 1e-10
    require(abs(float(value) * scale - expected) <= tolerance, f"{context}: stored {value}, expected {expected}")


def normalize(experiment, raw, source):
    placement = experiment == "placement"
    transfer = experiment.startswith("transfer_")
    attack_type = "untargeted" if placement or experiment.endswith("untargeted") else "targeted"
    source_model = "DenseNet-BC" if placement else "VGG16-BN" if experiment == "vgg_targeted" else "ResNet-18"
    receiver = ({"densenet": "DenseNet-BC", "vgg": "VGG16-BN"}[raw["receiving_model"]] if transfer else source_model)
    size = int(raw["patch_size"])
    seed = int(raw["patch_seed"] if transfer or placement else raw["seed"])
    if placement:
        train = {"fixed": "fixed_bottom_right", "random": "random_bottom_right_training_region"}[raw["arm"]]
        evaluate = {"matched_fixed": "fixed_bottom_right", "held_out": "held_out_top_left"}[raw["condition"]]
    else:
        train = evaluate = "fixed_bottom_right"
        if not transfer:
            require((int(raw["top"]), int(raw["left"])) == (32-size, 32-size), f"Unexpected position in {source}")
    total = int(raw["split_images"] if transfer or placement else raw["total"])
    clean, eligible = int(raw["clean_correct"]), int(raw["eligible"])
    learned = int(raw["successes"] if experiment == "vgg_targeted" else raw["learned_successes"])
    random = int(raw["control_successes"] if transfer or placement else raw["random_successes"])
    target = int(raw["target_class"]) if attack_type == "targeted" else None
    require(total == 10000 and 0 < eligible <= clean <= total, f"Invalid denominator in {source}")
    require(0 <= learned <= eligible and 0 <= random <= eligible, f"Invalid successes in {source}")
    if attack_type == "untargeted": require(eligible == clean, f"Untargeted denominator mismatch in {source}")
    if target is not None: require(0 <= target < 10, f"Invalid target in {source}")
    learned_pct, random_pct = 100 * learned / eligible, 100 * random / eligible
    gap = learned_pct - random_pct
    if transfer or placement:
        check_stored(raw["learned_asr"], learned_pct, 100, source)
        check_stored(raw["control_asr"], random_pct, 100, source)
        check_stored(raw["gap_pp"], gap, 1, source)
    else:
        check_stored(raw["targeted_asr_pct"] if experiment == "vgg_targeted" else raw["learned_asr_pct"], learned_pct, 1, source)
        check_stored(raw["random_asr_pct"], random_pct, 1, source)
        check_stored(raw["improvement_percentage_points"], gap, 1, source)
        check_stored(raw["clean_accuracy_pct"], 100 * clean / total, 1, source)
    return dict(experiment=experiment, attack_type=attack_type, source_model=source_model, evaluated_model=receiver, split="test", patch_size=size, target_class=target, patch_seed=seed, placement_training=train, placement_evaluation=evaluate, total_images=total, clean_correct=clean, clean_accuracy_pct=100*clean/total, eligible=eligible, learned_successes=learned, random_successes=random, learned_asr_pct=learned_pct, random_asr_pct=random_pct, gap_pp=gap, source_file=source)


def load_rows(root=ROOT):
    all_rows, hashes = [], {}
    for experiment, source in SOURCES.items():
        path = root / source
        hashes[source] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8-sig", newline="") as f:
            raw_rows = list(csv.DictReader(f))
        if experiment.startswith("transfer_") or experiment == "placement":
            require(all(row["split"] in ("test", "val") for row in raw_rows), f"Unknown split in {source}")
            raw_rows = [row for row in raw_rows if row["split"] == "test"]
        require(len(raw_rows) == EXPECTED_COUNTS[experiment], f"Unexpected test count in {source}")
        all_rows.extend(normalize(experiment, raw, source) for raw in raw_rows)
    validate_coverage(all_rows)
    return all_rows, hashes


def validate_coverage(rows):
    require(Counter(r["experiment"] for r in rows) == Counter(EXPECTED_COUNTS), "Source record counts mismatch")
    identities = [(r["experiment"], r["evaluated_model"], r["patch_size"], r["target_class"], r["patch_seed"], r["placement_training"], r["placement_evaluation"]) for r in rows]
    require(len(identities) == len(set(identities)), "Duplicate configurations")
    expected = set()
    for exp in SOURCES:
        receivers = ("DenseNet-BC", "VGG16-BN") if exp.startswith("transfer_") else (("DenseNet-BC",) if exp == "placement" else ("VGG16-BN",) if exp == "vgg_targeted" else ("ResNet-18",))
        sizes = (7, 16) if exp == "placement" else SIZES
        targets = range(10) if exp.endswith("targeted") and not exp.endswith("untargeted") else (None,)
        for receiver in receivers:
            for size in sizes:
                for target in targets:
                    for seed in SEEDS:
                        if exp == "vgg_targeted" and seed != 42 and (target != 0 or size not in (7,16)): continue
                        trains = ("fixed_bottom_right", "random_bottom_right_training_region") if exp == "placement" else ("fixed_bottom_right",)
                        evals = ("fixed_bottom_right", "held_out_top_left") if exp == "placement" else ("fixed_bottom_right",)
                        expected.update((exp, receiver, size, target, seed, train, ev) for train in trains for ev in evals)
    require(set(identities) == expected, "Missing or unexpected configuration")
    clean_by_model = defaultdict(set)
    eligibility_by_model_target = defaultdict(set)
    for row in rows:
        clean_by_model[row["evaluated_model"]].add((row["clean_correct"], row["total_images"]))
        if row["target_class"] is not None:
            eligibility_by_model_target[(row["evaluated_model"], row["target_class"])].add(row["eligible"])
    require(all(len(values) == 1 for values in clean_by_model.values()), "Inconsistent receiver clean accuracy")
    require(all(len(values) == 1 for values in eligibility_by_model_target.values()), "Inconsistent receiver targeted eligibility")
    groups = defaultdict(list)
    for row in rows:
        if row["experiment"] == "placement": groups[(row["patch_size"], row["patch_seed"], row["placement_evaluation"])].append(row)
    for group in groups.values():
        require(len(group) == 2 and group[0]["random_successes"] == group[1]["random_successes"] and group[0]["eligible"] == group[1]["eligible"], "Placement shared control mismatch")


def stats(values):
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values) if len(values) > 1 else None, "min": min(values), "max": max(values), "range": max(values)-min(values) if len(values) > 1 else None}


def summarize_group(group):
    first = group[0]
    targeted = first["attack_type"] == "targeted"
    metric_fields = ("learned_asr_pct", "random_asr_pct", "gap_pp")
    by_target = defaultdict(list)
    for row in group: by_target[row["target_class"]].append(row)
    class_data = []
    for target, records in sorted(by_target.items(), key=lambda item: -1 if item[0] is None else item[0]):
        records = sorted(records, key=lambda r: r["patch_seed"])
        entry = {"target_class": target, "target_name": CLASS_NAMES[target] if target is not None else None, "seeds": [r["patch_seed"] for r in records], "seed_count": len(records), "per_seed": [{"seed": r["patch_seed"], **{f: r[f] for f in metric_fields}} for r in records]}
        entry.update({f: stats([r[f] for r in records]) for f in metric_fields})
        class_data.append(entry)
    if targeted: require(len(class_data) == 10, "Targeted aggregate needs all ten classes")
    result = {k: first[k] for k in ("experiment", "attack_type", "source_model", "evaluated_model", "patch_size", "placement_training", "placement_evaluation")}
    result.update(configurations=len(group), target_classes=len(class_data) if targeted else 0, seed_coverage={str(c["target_class"]): c["seeds"] for c in class_data} if targeted else class_data[0]["seeds"], per_target_class=class_data if targeted else [], seed_aggregation="within each target, then equal weight across targets" if targeted else "equal weight across available seeds")
    for field in metric_fields:
        class_means = [c[field]["mean"] for c in class_data]
        result[field] = statistics.mean(class_means)
        result[field.replace("_asr_pct", "").replace("_pp", "") + "_class_sd_pp"] = statistics.stdev(class_means) if targeted else None
    # A size-level seed SD is meaningful only with the same complete seed set for every target.
    seed_sets = [tuple(c["seeds"]) for c in class_data]
    common = seed_sets[0] if all(s == seed_sets[0] for s in seed_sets) and len(seed_sets[0]) > 1 else ()
    result["size_level_seed_values"] = []
    for seed in common:
        matched = [r for r in group if r["patch_seed"] == seed]
        result["size_level_seed_values"].append({"seed": seed, **{f: statistics.mean(r[f] for r in matched) for f in metric_fields}})
    for field, prefix, suffix in (("learned_asr_pct", "learned", "pct"), ("random_asr_pct", "random", "pct"), ("gap_pp", "gap", "pp")):
        values = [r[field] for r in result["size_level_seed_values"]]
        data = stats(values) if values else None
        result[f"{prefix}_seed_sd_pp"] = data["sample_sd"] if data else None
        result[f"{prefix}_seed_min_{suffix}"] = data["min"] if data else None
        result[f"{prefix}_seed_max_{suffix}"] = data["max"] if data else None
        result[f"{prefix}_seed_range_pp"] = data["range"] if data else None
    return result


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("experiment", "evaluated_model", "patch_size", "placement_training", "placement_evaluation"))
        groups[key].append(row)
    entries = [summarize_group(groups[key]) for key in sorted(groups)]
    attack = [r for r in entries if r["experiment"] != "placement"]
    placement = [r for r in entries if r["experiment"] == "placement"]
    require(len(attack) == 28 and len(placement) == 8, "Unexpected summary coverage")
    return attack, placement


def compare_reports(root, attack, placement):
    """Compare displayed final-test means and per-target rows at printed precision."""
    entries = attack + placement
    checks, mismatches = 0, []
    def check(exp, model, size, field, displayed, places, train=None, ev=None, target=None):
        nonlocal checks
        match = next(r for r in entries if r["experiment"] == exp and r["evaluated_model"] == model and r["patch_size"] == int(size) and (train is None or r["placement_training"] == train) and (ev is None or r["placement_evaluation"] == ev))
        actual = match[field] if target is None else next(c for c in match["per_target_class"] if c["target_name"] == target)[field]["mean"]
        checks += 1
        if abs(actual-float(displayed)) > 0.5*10**(-places)+1e-9:
            mismatches.append(dict(experiment=exp, model=model, size=int(size), target=target, field=field, reported=float(displayed), recalculated=actual, displayed_decimal_places=places))
    for exp in ("resnet_untargeted", "resnet_targeted", "vgg_targeted"):
        text = (root / SOURCES[exp]).with_name("final_test_summary.md").read_text(encoding="utf-8-sig")
        model = "VGG16-BN" if exp.startswith("vgg") else "ResNet-18"
        if exp.startswith("resnet"):
            line = next(line for line in text.splitlines() if line.startswith("Mean test ASR by size"))
            matches = re.findall(r"(3|5|7|16)x\1: ([\d.]+)% / ([\d.]+)%", line)
            require(len(matches) == 4, f"Report parse failure {exp}")
            for size, learned, random in matches:
                check(exp, model, size, "learned_asr_pct", learned, 2); check(exp, model, size, "random_asr_pct", random, 2)
        else:
            learned_line = next(line for line in text.splitlines() if line.startswith("Mean ASR across"))
            random_line = next(line for line in text.splitlines() if line.startswith("Random controls are"))
            for line, field in ((learned_line,"learned_asr_pct"),(random_line,"random_asr_pct")):
                matches = re.findall(r"(3|5|7|16)x\1: ([\d.]+)%", line)
                require(len(matches)==4, f"Report parse failure {exp} {field}")
                for size, value in matches: check(exp,model,size,field,value,2)
            matches = re.findall(r"(3|5|7|16)x\1: ([+-][\d.]+) pp", random_line)
            require(len(matches)==4, "VGG gap report parse failure")
            for size, value in matches: check(exp,model,size,"gap_pp",value,2)
    for exp in ("transfer_untargeted", "transfer_targeted"):
        text = (root / SOURCES[exp]).with_name("final_test_summary.md").read_text(encoding="utf-8-sig")
        matches = re.findall(r"^\| (3|5|7|16) \| ([\d.]+)% / ([+-][\d.]+)[^|]*\| ([\d.]+)% / ([+-][\d.]+)[^|]*\|", text, re.M)
        require(len(matches)==4, f"Report parse failure {exp}")
        for size, dl, dg, vl, vg in matches:
            for model, field, value in (("DenseNet-BC","learned_asr_pct",dl),("DenseNet-BC","gap_pp",dg),("VGG16-BN","learned_asr_pct",vl),("VGG16-BN","gap_pp",vg)):
                check(exp,model,size,field,value,2)
        if exp == "transfer_targeted":
            matches = re.findall(r"^\| ("+"|".join(CLASS_NAMES)+r") \| ([\d.]+)% / ([+-][\d.]+) \([^|]*\| ([\d.]+)% / ([+-][\d.]+) \([^|]*\|", text, re.M)
            require(len(matches)==10, "Transfer target report parse failure")
            for target, dl, dg, vl, vg in matches:
                for model, field, value in (("DenseNet-BC","learned_asr_pct",dl),("DenseNet-BC","gap_pp",dg),("VGG16-BN","learned_asr_pct",vl),("VGG16-BN","gap_pp",vg)):
                    check(exp,model,16,field,value,1,target=target)
    text = (root / SOURCES["placement"]).with_name("final_test_summary.md").read_text(encoding="utf-8-sig")
    matches = re.findall(r"^\| (7|16)x\1 \| (Training position|Unseen positions) \| (?:\*\*)?([+-]?[\d.]+)(?:\*\*)?[^|]*\| (?:\*\*)?([+-]?[\d.]+)", text, re.M)
    require(len(matches)==4, "Placement report parse failure")
    for size, condition, fixed, random in matches:
        ev = "fixed_bottom_right" if condition == "Training position" else "held_out_top_left"
        for train, value in (("fixed_bottom_right",fixed),("random_bottom_right_training_region",random)):
            check("placement","DenseNet-BC",size,"gap_pp",value,2,train=train,ev=ev)
    return {"displayed_values_checked": checks, "mismatches": mismatches, "method": "Compare report values with count-derived means at their displayed precision."}


def csv_text(rows, fields):
    import io
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        flat = dict(row)
        if isinstance(flat.get("seed_coverage"), (dict, list)): flat["seed_coverage"] = json.dumps(flat["seed_coverage"], sort_keys=True, separators=(",", ":"))
        writer.writerow(flat)
    return f.getvalue()


def generate(root=ROOT, review=None):
    rows, hashes = load_rows(root)
    attack, placement = summarize(rows)
    report_comparison = compare_reports(root, attack, placement)
    summary = {"generator": "scripts.consolidate_final_results", "scope": "Official CIFAR-10 test only", "input_csv_sha256": hashes, "source_test_record_counts": dict(Counter(r["experiment"] for r in rows)), "test_records": len(rows), "attack_summary": attack, "placement_summary": placement, "report_comparison": report_comparison}
    content_hash = hashlib.sha256(json.dumps(summary, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()
    if review is not None and review.get("content_sha256") == content_hash:
        summary["human_review"] = review
    return {"all_test_results.csv": csv_text(rows, ROW_FIELDS), "attack_summary.csv": csv_text(attack, SUMMARY_FIELDS), "placement_summary.csv": csv_text(placement, SUMMARY_FIELDS), "summary.json": json.dumps(summary, indent=2, ensure_ascii=True) + "\n"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="final_results/consolidated", help="Output directory, relative to the repository root unless absolute")
    args = parser.parse_args()
    output = Path(args.output)
    if not output.is_absolute(): output = ROOT / output
    output = output.resolve()
    for source in SOURCES.values():
        source_dir = (ROOT / source).parent.resolve()
        require(output != source_dir and source_dir not in output.parents, "Output must not be inside an original experiment directory")
    existing = [output / name for name in ("all_test_results.csv", "attack_summary.csv", "placement_summary.csv", "summary.json") if (output / name).exists()]
    previous = {}
    if existing:
        marker = output / "summary.json"
        require(marker.exists(), "Refusing to overwrite files without a consolidated summary")
        previous = json.loads(marker.read_text(encoding="utf-8"))
        require(previous.get("generator") == "scripts.consolidate_final_results" or (previous.get("scope") == "Official CIFAR-10 test only" and "input_csv_sha256" in previous), "Refusing to overwrite unrecognized output")
    products = generate(review=previous.get("human_review"))
    output.mkdir(parents=True, exist_ok=True)
    for name, content in products.items():
        (output / name).write_text(content, encoding="utf-8", newline="")
    summary = json.loads(products["summary.json"])
    print(f"Wrote {summary['test_records']} test rows, {len(summary['attack_summary'])} attack summaries and {len(summary['placement_summary'])} placement summaries.")
    print(f"Compared {summary['report_comparison']['displayed_values_checked']} reported values; mismatches: {len(summary['report_comparison']['mismatches'])}.")


if __name__ == "__main__":
    main()
