"""Tests for the cross-model transfer evaluation entry point.

The artifact checks run against the real committed patches, since those are
small and tracked. The evaluation path itself is exercised with a synthetic
model so no checkpoint or dataset download is required.
"""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from evaluation.metrics import untargeted_asr
from evaluation.placement import fixed_placement
from scripts.transfer_eval import load_artifacts, load_receiving_model, sha256

ARTIFACT_DIR = Path("artifacts/resnet-untargeted")
pytestmark = pytest.mark.skipif(
    not (ARTIFACT_DIR / "manifest.json").is_file(),
    reason="artifacts/resnet-untargeted is not present on this branch",
)


class TestArtifactLoading:
    def test_committed_artifacts_match_their_manifest_hashes(self):
        manifest, entries = load_artifacts(ARTIFACT_DIR)
        assert [int(entry["size"]) for entry, _ in entries] == [3, 5, 7, 16]
        assert manifest["placement"]["policy"] == "fixed_bottom_right"

    def test_every_artifact_carries_a_matched_random_control(self):
        _, entries = load_artifacts(ARTIFACT_DIR)
        for entry, payload in entries:
            size = int(entry["size"])
            assert payload["learned_patch"].shape == (3, size, size)
            assert payload["random_patch"].shape == (3, size, size)
            # A control identical to the learned patch would make the
            # occlusion comparison vacuous.
            assert not torch.equal(payload["learned_patch"], payload["random_patch"])

    def test_patches_are_in_the_expected_pixel_range(self):
        _, entries = load_artifacts(ARTIFACT_DIR)
        for _, payload in entries:
            for key in ("learned_patch", "random_patch"):
                tensor = payload[key]
                assert tensor.dtype == torch.float32
                assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0

    def test_locations_are_bottom_right_for_their_size(self):
        _, entries = load_artifacts(ARTIFACT_DIR)
        for entry, payload in entries:
            size = int(entry["size"])
            top, left = (int(value) for value in payload["location"])
            assert (top, left) == (32 - size, 32 - size)

    def test_a_tampered_artifact_is_rejected(self, tmp_path):
        manifest = json.loads((ARTIFACT_DIR / "manifest.json").read_text())
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        # Copy one real artifact, then flip a byte in the manifest's hash so
        # the stored and actual digests disagree.
        name = manifest["patches"][0]["file"]
        (tmp_path / name).write_bytes((ARTIFACT_DIR / name).read_bytes())
        manifest["patches"] = [dict(manifest["patches"][0], sha256="0" * 64)]
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="sha256"):
            load_artifacts(tmp_path)

    def test_a_missing_tensor_key_is_rejected(self, tmp_path):
        payload = torch.load(ARTIFACT_DIR / "size-3.pt", map_location="cpu",
                             weights_only=True)
        del payload["random_patch"]
        path = tmp_path / "size-3.pt"
        torch.save(payload, path)
        (tmp_path / "manifest.json").write_text(json.dumps({
            "placement": {"policy": "fixed_bottom_right"},
            "patches": [{"file": "size-3.pt", "size": 3, "location": [29, 29],
                         "sha256": sha256(path)}],
        }))
        with pytest.raises(ValueError, match="random_patch"):
            load_artifacts(tmp_path)

    def test_a_size_disagreement_is_rejected(self, tmp_path):
        payload = torch.load(ARTIFACT_DIR / "size-3.pt", map_location="cpu",
                             weights_only=True)
        path = tmp_path / "size-3.pt"
        torch.save(payload, path)
        (tmp_path / "manifest.json").write_text(json.dumps({
            "placement": {"policy": "fixed_bottom_right"},
            "patches": [{"file": "size-3.pt", "size": 7, "location": [25, 25],
                         "sha256": sha256(path)}],
        }))
        with pytest.raises(ValueError, match="patch_size"):
            load_artifacts(tmp_path)


def test_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "blob"
    path.write_bytes(b"ece661" * 1000)
    assert sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_unknown_receiving_model_is_rejected():
    with pytest.raises(ValueError, match="unknown model"):
        load_receiving_model("alexnet", "unused.pt", torch.device("cpu"))


class TestTransferProtocol:
    """The protocol invariants the reported numbers depend on."""

    class BrightPatchDetector(torch.nn.Module):
        """Predicts 1 when the bottom-right corner is bright, else 0."""

        def forward(self, images):
            corner = images[:, :, -3:, -3:].mean(dim=(1, 2, 3))
            return torch.stack([1.0 - corner, corner], dim=1)

    def test_learned_and_control_share_one_eligibility_mask(self):
        from evaluation.evaluator import collect_predictions
        from torch.utils.data import DataLoader, TensorDataset

        images = torch.zeros(8, 3, 32, 32)
        labels = torch.zeros(8, dtype=torch.long)
        loader = DataLoader(TensorDataset(images, labels), batch_size=4)
        model = self.BrightPatchDetector()
        placement = lambda n: fixed_placement(n, 32, 3, top=29, left=29)

        learned = collect_predictions(model, loader, device=torch.device("cpu"),
                                      patch=torch.ones(3, 3, 3), placement=placement)
        control = collect_predictions(model, loader, device=torch.device("cpu"),
                                      patch=torch.zeros(3, 3, 3), placement=placement)

        # Same model, same images: clean predictions must be identical, which
        # is what makes the two ASR values comparable.
        assert torch.equal(learned.clean_predictions, control.clean_predictions)
        assert untargeted_asr(learned).total == untargeted_asr(control).total

    def test_a_bright_patch_flips_predictions_and_a_dark_one_does_not(self):
        from evaluation.evaluator import collect_predictions
        from torch.utils.data import DataLoader, TensorDataset

        images = torch.zeros(8, 3, 32, 32)
        labels = torch.zeros(8, dtype=torch.long)
        loader = DataLoader(TensorDataset(images, labels), batch_size=4)
        model = self.BrightPatchDetector()
        placement = lambda n: fixed_placement(n, 32, 3, top=29, left=29)

        bright = collect_predictions(model, loader, device=torch.device("cpu"),
                                      patch=torch.ones(3, 3, 3), placement=placement)
        dark = collect_predictions(model, loader, device=torch.device("cpu"),
                                    patch=torch.zeros(3, 3, 3), placement=placement)
        assert untargeted_asr(bright).rate == 1.0
        assert untargeted_asr(dark).rate == 0.0


class TestTeammateCheckpointLoading:
    """Teammates store weights under different keys; loading must be strict."""

    def _vgg_like(self):
        return torch.nn.Sequential(torch.nn.Linear(4, 3))

    @pytest.mark.parametrize("key", ["model_state", "model_state_dict", "state_dict"])
    def test_accepts_each_known_state_key(self, tmp_path, key):
        from scripts.transfer_eval import _load_teammate_checkpoint

        model = self._vgg_like()
        path = tmp_path / "ck.pt"
        torch.save({key: model.state_dict(), "epoch": 7}, path)
        loaded = _load_teammate_checkpoint(self._vgg_like(), path, torch.device("cpu"))
        assert not loaded.training
        assert all(not p.requires_grad for p in loaded.parameters())

    def test_accepts_a_bare_state_dict(self, tmp_path):
        from scripts.transfer_eval import _load_teammate_checkpoint

        path = tmp_path / "bare.pt"
        torch.save(self._vgg_like().state_dict(), path)
        assert _load_teammate_checkpoint(self._vgg_like(), path, torch.device("cpu"))

    def test_a_mismatched_architecture_is_not_tolerated(self, tmp_path):
        from scripts.transfer_eval import _load_teammate_checkpoint

        path = tmp_path / "wrong.pt"
        torch.save({"model_state": torch.nn.Sequential(
            torch.nn.Linear(9, 3)).state_dict()}, path)
        # Loading non-strictly here would leave layers randomly initialized
        # and still produce ASR numbers, so this must raise.
        with pytest.raises(RuntimeError):
            _load_teammate_checkpoint(self._vgg_like(), path, torch.device("cpu"))

    def test_reads_the_recorded_accuracy_under_each_known_key(self, tmp_path):
        from scripts.transfer_eval import read_recorded_accuracy

        for key in ("best_val_accuracy", "val_accuracy", "best_accuracy"):
            path = tmp_path / f"{key}.pt"
            torch.save({"model_state": {}, key: 0.9398}, path)
            assert read_recorded_accuracy(path) == pytest.approx(0.9398)

    def test_missing_recorded_accuracy_returns_none(self, tmp_path):
        from scripts.transfer_eval import read_recorded_accuracy

        path = tmp_path / "none.pt"
        torch.save({"model_state": {}}, path)
        assert read_recorded_accuracy(path) is None
