"""Review provenance checks that do not run inference or modify results."""

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_vgg_review_is_scoped_and_attached_to_current_results():
    directory = ROOT / "final_results/vgg/targeted"
    manifest = json.loads((directory / "evaluation_manifest.json").read_text(encoding="utf-8"))
    review = manifest["human_verification"]
    assert (review["status"], review["reviewer"]) == ("COMPLETED", "Felix Xu")
    assert review["reviewed_results_csv_sha256"] == hashlib.sha256((directory / "results.csv").read_bytes()).hexdigest()
    assert "44" in review["scope"] and "not an independent rerun" in review["limitations"].lower()
    assert "at the time" in manifest["automated_verification"]["human_verification"].lower()
    assert "ai_assistance" not in manifest


def test_new_vgg_evaluation_does_not_inherit_existing_owner_review():
    source = ROOT / "scripts/final_vgg_targeted.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    values = [node.value.value for node in ast.walk(tree)
              if isinstance(node, ast.Assign) and len(node.targets) == 1
              and isinstance(node.targets[0], ast.Subscript)
              and isinstance(node.targets[0].slice, ast.Constant)
              and node.targets[0].slice.value == "human_verification"
              and isinstance(node.value, ast.Constant)]
    assert values == ["No owner review is bound to this newly generated evaluation."]
