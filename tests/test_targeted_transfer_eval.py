"""Tests for targeted cross-model transfer evaluation.

Two things here are easy to get wrong and would still produce a full table
of plausible numbers:

  - The targeted denominator must exclude images whose true label already
    equals the target. Counting them inflates every row, and the inflation
    is invisible without the counts.
  - The targeted manifest's schema differs from the untargeted one. A loader
    that reads the wrong field would silently mismatch sizes or targets.
"""

import json
from pathlib import Path

import pytest
import torch

from evaluation.metrics import PredictionRecord, targeted_asr
from scripts.targeted_transfer_eval import load_targeted_artifacts, sha256

ARTIFACT_DIR = Path("artifacts/resnet-targeted")
has_artifacts = (ARTIFACT_DIR / "manifest.json").is_file()


def write_manifest(directory, patches, source_hash="a" * 64):
    (directory / "manifest.json").write_text(json.dumps({
        "source_model": "CIFAR-adapted ResNet-18",
        "source_checkpoint_sha256": source_hash,
        "placement": "fixed_bottom_right; location=(32-size, 32-size)",
        "optimization": {"steps": 500},
        "data": {"provenance": {"split_file_sha256": "b" * 64}},
        "asr_denominator": "clean-correct, true label != target",
        "patches": patches,
    }))


def write_patch(path, *, size=3, target=0, source_hash="a" * 64):
    torch.save({
        "learned_patch": torch.rand(3, size, size),
        "random_patch": torch.rand(3, size, size),
        "location": [32 - size, 32 - size],
        "patch_size": size,
        "target_class": target,
        "checkpoint_sha256": source_hash,
    }, path)
    return sha256(path)


def entry(name, *, size=3, target=0, digest="0" * 64):
    return {"file": name, "patch_size": size, "target_class": target,
            "location": [32 - size, 32 - size], "sha256": digest}


class TestTargetedDenominator:
    """The rule that separates targeted ASR from untargeted ASR."""

    def _record(self, labels, clean, patched):
        return PredictionRecord(torch.tensor(labels), torch.tensor(clean),
                                torch.tensor(patched))

    def test_images_already_labelled_as_the_target_are_excluded(self):
        # Four images, two of them truly class 0. All classified correctly
        # when clean; all predicted 0 when patched.
        record = self._record([0, 0, 1, 2], [0, 0, 1, 2], [0, 0, 0, 0])
        rate = targeted_asr(record, target_class=0)
        # Only the class-1 and class-2 images are eligible, and both flipped.
        assert (rate.successes, rate.total) == (2, 2)

    def test_misclassified_images_are_excluded(self):
        record = self._record([1, 2], [9, 2], [0, 0])
        rate = targeted_asr(record, target_class=0)
        assert (rate.successes, rate.total) == (1, 1)

    def test_a_wrong_but_non_target_prediction_is_not_a_success(self):
        # Untargeted would count this; targeted must not.
        record = self._record([1, 2], [1, 2], [5, 5])
        rate = targeted_asr(record, target_class=0)
        assert (rate.successes, rate.total) == (0, 2)

    def test_an_empty_denominator_is_none_not_zero(self):
        record = self._record([0, 0], [0, 0], [0, 0])
        assert targeted_asr(record, target_class=0).rate is None

    def test_the_denominator_changes_with_the_target(self):
        record = self._record([0, 1, 1, 1], [0, 1, 1, 1], [0, 0, 0, 0])
        # One image is class 0, three are class 1.
        assert targeted_asr(record, 0).total == 3
        assert targeted_asr(record, 1).total == 1


class TestManifestLoading:
    def test_a_tampered_patch_is_rejected(self, tmp_path):
        write_patch(tmp_path / "p.pt")
        write_manifest(tmp_path, [entry("p.pt")])
        with pytest.raises(ValueError, match="sha256"):
            load_targeted_artifacts(tmp_path)

    def test_a_size_disagreement_is_rejected(self, tmp_path):
        digest = write_patch(tmp_path / "p.pt", size=3)
        write_manifest(tmp_path, [entry("p.pt", size=7, digest=digest)])
        with pytest.raises(ValueError, match="patch_size"):
            load_targeted_artifacts(tmp_path)

    def test_a_target_disagreement_is_rejected(self, tmp_path):
        digest = write_patch(tmp_path / "p.pt", target=0)
        write_manifest(tmp_path, [entry("p.pt", target=5, digest=digest)])
        with pytest.raises(ValueError, match="target_class"):
            load_targeted_artifacts(tmp_path)

    def test_a_patch_from_another_source_checkpoint_is_rejected(self, tmp_path):
        """Mixing runs would silently break comparability with untargeted."""
        digest = write_patch(tmp_path / "p.pt", source_hash="c" * 64)
        write_manifest(tmp_path, [entry("p.pt", digest=digest)], source_hash="a" * 64)
        with pytest.raises(ValueError, match="not one set"):
            load_targeted_artifacts(tmp_path)

    def test_a_missing_tensor_key_is_rejected(self, tmp_path):
        path = tmp_path / "p.pt"
        torch.save({"learned_patch": torch.rand(3, 3, 3), "patch_size": 3,
                    "location": [29, 29], "target_class": 0}, path)
        write_manifest(tmp_path, [entry("p.pt", digest=sha256(path))])
        with pytest.raises(ValueError, match="random_patch"):
            load_targeted_artifacts(tmp_path)

    def test_an_empty_filter_result_is_rejected(self, tmp_path):
        # Silently evaluating nothing would write an empty results file that
        # looks like a completed run.
        digest = write_patch(tmp_path / "p.pt", size=3, target=0)
        write_manifest(tmp_path, [entry("p.pt", digest=digest)])
        with pytest.raises(ValueError, match="no patches matched"):
            load_targeted_artifacts(tmp_path, sizes={16})

    def test_filters_select_the_requested_subset(self, tmp_path):
        rows = []
        for size in (3, 7):
            for target in (0, 1):
                name = f"t{target}-s{size}.pt"
                digest = write_patch(tmp_path / name, size=size, target=target)
                rows.append(entry(name, size=size, target=target, digest=digest))
        write_manifest(tmp_path, rows)
        _, selected = load_targeted_artifacts(tmp_path, targets={1}, sizes={7})
        assert len(selected) == 1
        assert selected[0][0]["target_class"] == 1
        assert selected[0][0]["patch_size"] == 7


@pytest.mark.skipif(not has_artifacts, reason="artifacts/resnet-targeted not present")
class TestCommittedArtifacts:
    def test_all_forty_patches_verify(self):
        manifest, entries = load_targeted_artifacts(ARTIFACT_DIR)
        assert len(entries) == 40
        assert sorted({int(e["target_class"]) for e, _ in entries}) == list(range(10))
        assert sorted({int(e["patch_size"]) for e, _ in entries}) == [3, 5, 7, 16]

    def test_patches_are_valid_images_with_distinct_controls(self):
        _, entries = load_targeted_artifacts(ARTIFACT_DIR)
        for _, payload in entries:
            for key in ("learned_patch", "random_patch"):
                tensor = payload[key]
                assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0
            assert not torch.equal(payload["learned_patch"], payload["random_patch"])

    def test_the_source_checkpoint_matches_the_untargeted_run(self):
        """Comparability of the two attack types depends on this."""
        targeted = json.loads((ARTIFACT_DIR / "manifest.json").read_text())
        untargeted = json.loads(
            Path("artifacts/resnet-untargeted/manifest.json").read_text())
        assert (targeted["source_checkpoint_sha256"]
                == untargeted["victim"]["best_checkpoint_sha256"])
