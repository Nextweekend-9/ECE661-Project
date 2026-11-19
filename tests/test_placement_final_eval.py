"""Helpers of the placement re-evaluation script, on synthetic inputs."""

import copy
import json

import pytest
import torch

from scripts import placement_final_eval as final


def row(size, condition, base):
    def arm(offset):
        return {"learned": {"successes": base + offset, "total": 1000, "rate": None},
                "control": {"successes": base, "total": 1000, "rate": None},
                "gap_pp": None}
    return {"patch_size": size, "condition": condition,
            "fixed_arm": arm(5), "random_arm": arm(9)}


ROWS = [row(7, "matched_fixed", 10), row(7, "held_out", 20),
        row(16, "matched_fixed", 300), row(16, "held_out", 400)]


def test_identical_counts_have_no_mismatch():
    assert final.compare_counts(copy.deepcopy(ROWS), ROWS) == []


def test_any_changed_count_is_reported():
    fresh = copy.deepcopy(ROWS)
    fresh[3]["random_arm"]["control"]["successes"] += 1
    fresh[0]["fixed_arm"]["learned"]["total"] -= 1
    mismatches = final.compare_counts(fresh, ROWS)
    assert {(m[0], m[1], m[2], m[3]) for m in mismatches} == {
        (16, "held_out", "random", "control"), (7, "matched_fixed", "fixed", "learned")}


def write_run(path, **optimization):
    path.write_text(json.dumps({
        "experiment": "placement_extension", "model": "densenet",
        "checkpoint_sha256": "abc", "held_out_fraction": 0.25,
        "optimization": {"seed": 43, "shared_by_both_arms": True, **optimization},
        "results": ROWS}))
    return path


def test_budget_probe_is_refused(tmp_path):
    path = write_run(tmp_path / "probe.json", shared_by_both_arms=False)
    with pytest.raises(ValueError, match="budget probe"):
        final.load_run(path)


def test_non_placement_file_is_refused(tmp_path):
    path = tmp_path / "other.json"
    path.write_text(json.dumps({"experiment": "untargeted_transfer"}))
    with pytest.raises(ValueError, match="not a placement-extension"):
        final.load_run(path)


def save(path, size, arm, kind, **overrides):
    provenance = {"patch_size": size, "arm": f"{arm}_arm", "kind": kind,
                  "seed": 43, "checkpoint_sha256": "abc", **overrides}
    torch.save({"patch": torch.rand(3, size, size), "provenance": provenance}, path)


def test_patches_from_another_run_are_refused(tmp_path):
    run = final.load_run(write_run(tmp_path / "run.json"))
    for arm in final.ARMS:
        for kind in ("learned", "control"):
            save(tmp_path / f"size-7-{arm}-{kind}.pt", 7, arm, kind)
    assert len(final.load_patches(tmp_path, run, [7])) == 4
    save(tmp_path / "size-7-random-learned.pt", 7, "random", "learned", seed=44)
    with pytest.raises(ValueError, match="seed=44"):
        final.load_patches(tmp_path, run, [7])


def test_committed_runs_and_patches_load():
    """The three committed seed runs and their 32 patch files are consistent."""
    from pathlib import Path

    for stem in ("densenet-placement", "densenet-placement-seed43",
                 "densenet-placement-seed44"):
        path = Path("artifacts/placement") / f"{stem}.json"
        run = final.load_run(path)
        sizes = sorted({r["patch_size"] for r in run["results"]})
        patches = final.load_patches(path.parent / "patches" / stem, run, sizes)
        assert len(patches) == 8
