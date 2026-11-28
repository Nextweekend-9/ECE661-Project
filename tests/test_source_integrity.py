"""Verify historical source hashes and Git checkout conversions without inference."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from scripts import audit_final_results as audit
from scripts import consolidate_final_results as consolidate
from scripts import plot_publication_figures as publication


ROOT = Path(__file__).resolve().parents[1]
WHITEBOX_LF_SHA256 = {
    "final_results/resnet/untargeted/results.csv": "c57c6e9f9d807b42acace2050cc0eadd225c8eafe830426ff699d4207b5b0f43",
    "final_results/resnet/targeted/results.csv": "22ff876dec0c52c788865c5565bc8548302abaf86296617d3100ef744839b16c",
    "final_results/vgg/targeted/results.csv": "eb0d39967e69c0899461db0cbdbc7c1ec9a2b0c999d5241e955338e3466b22f4",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def filtered_checkout(path, autocrlf, eol):
    return git("-c", f"core.autocrlf={autocrlf}", "-c", f"core.eol={eol}",
               "cat-file", "--filters", "HEAD:" + path)


@pytest.mark.parametrize("path,normalized_sha", WHITEBOX_LF_SHA256.items())
def test_whitebox_historical_raw_and_git_object_hashes(path, normalized_sha):
    working = (ROOT / path).read_bytes()
    obj = git("cat-file", "blob", "HEAD:" + path)
    summary = json.loads((ROOT / "final_results/consolidated/summary.json").read_text(encoding="utf-8"))
    report = json.loads((ROOT / "final_results/audit/audit_results.json").read_text(encoding="utf-8"))
    expected = summary["input_csv_sha256"][path]
    assert digest(working) == expected == report["input_csv_sha256"][path]
    assert b"\r" not in obj and b"\r" not in working.replace(b"\r\n", b"")
    assert working.replace(b"\r\n", b"\n") == obj
    assert digest(obj) == normalized_sha and digest(working) != normalized_sha
    for setting in ("false", "true", "input"):
        for eol in ("lf", "crlf"):
            assert filtered_checkout(path, setting, eol) == working


def test_vgg_owner_review_still_binds_historical_raw_bytes():
    manifest = json.loads((ROOT / "final_results/vgg/targeted/evaluation_manifest.json").read_text(encoding="utf-8"))
    path = "final_results/vgg/targeted/results.csv"
    assert manifest["human_verification"]["reviewed_results_csv_sha256"] == digest((ROOT / path).read_bytes())


def test_normalization_does_not_hide_a_content_change():
    path = next(iter(WHITEBOX_LF_SHA256))
    original = (ROOT / path).read_bytes()
    changed = bytearray(original)
    changed[0] ^= 1
    assert digest(bytes(changed).replace(b"\r\n", b"\n")) != WHITEBOX_LF_SHA256[path]


def test_checked_out_tracked_sources_and_figure_inputs_are_byte_stable():
    manifest = json.loads((ROOT / "final_results/publication_figures/figure_manifest.json").read_text(encoding="utf-8"))
    paths = set(consolidate.SOURCES.values())
    paths.update(("final_results/consolidated/attack_summary.csv", "final_results/consolidated/placement_summary.csv"))
    for figure in manifest["figures"]:
        paths.update(figure["input_sha256"])
    tracked = {p.decode("utf-8") for p in git("ls-files", "-z").split(b"\0") if p}
    # These three metadata files have authorized uncommitted revisions, so the
    # HEAD objects intentionally differ. Their checkout attributes are checked
    # separately and their current content is checked via the revision manifest.
    revised = set(publication.METADATA_EXCLUSIONS)
    paths = (paths & tracked) - revised
    assert len(paths) == 22
    for path in sorted(paths):
        working = (ROOT / path).read_bytes()
        for setting in ("false", "true", "input"):
            for eol in ("lf", "crlf"):
                assert filtered_checkout(path, setting, eol) == working, (path, setting, eol)


def test_revised_metadata_checkout_attributes_match_current_bytes():
    for path, newline in (("final_results/consolidated/summary.json", "lf"),
                          ("final_results/vgg/targeted/evaluation_manifest.json", "lf"),
                          ("final_results/audit/attack_examples_verification.json", "crlf")):
        attributes = git("check-attr", "text", "eol", "--", path).decode("utf-8")
        assert f"{path}: text: set" in attributes
        assert f"{path}: eol: {newline}" in attributes
        data = (ROOT / path).read_bytes()
        assert (b"\r\n" not in data) if newline == "lf" else (b"\n" not in data.replace(b"\r\n", b""))


def test_consolidated_audit_and_figure_sources_still_match():
    audit.source_integrity()
    manifest = json.loads((ROOT / "final_results/publication_figures/figure_manifest.json").read_text(encoding="utf-8"))
    checked = {}
    for figure in manifest["figures"]:
        for name, expected in figure["input_sha256"].items():
            if name not in checked:
                checked[name] = digest((ROOT / name).read_bytes())
            assert publication.accepted_input_revision(manifest, name, expected, checked[name], ROOT), name
    data = publication.figure_data()
    plot_hash = digest(json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    assert plot_hash == manifest["plot_data_sha256"]
    ledger = json.loads((ROOT / "final_results/publication_figures/human_visual_review.json").read_text(encoding="utf-8"))
    assert len(ledger["reviewed_output_sha256"]) == 20
    for name, expected in ledger["reviewed_output_sha256"].items():
        assert digest((ROOT / "final_results/publication_figures" / name).read_bytes()) == expected
