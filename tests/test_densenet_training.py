"""Fast offline tests for the from-scratch DenseNet training loop.

Uses tiny synthetic batches rather than real CIFAR-10 so the training
mechanics are covered without GPU time or a dataset download. The real run
happens on Colab via scripts/train_densenet.py.
"""

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from models.densenet import DenseNet121CIFAR10, load_trained_densenet
from training.densenet import (
    ARCHITECTURE,
    TrainConfig,
    evaluate,
    make_optimizer_scheduler,
    seed_everything,
    train_one_epoch,
)

DEVICE = torch.device("cpu")


@pytest.fixture(scope="module")
def tiny_loader():
    torch.manual_seed(0)
    images = torch.rand(8, 3, 32, 32)
    labels = torch.randint(0, 10, (8,))
    return DataLoader(TensorDataset(images, labels), batch_size=4, shuffle=False)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return DenseNet121CIFAR10(pretrained=False)


def config(**overrides):
    base = dict(data_root="data/cifar10", output_dir="unused", device="cpu", max_epochs=1)
    base.update(overrides)
    return TrainConfig(**base)


class TestTrainConfig:
    def test_rejects_bad_hyperparameters(self):
        for bad in (dict(learning_rate=0), dict(learning_rate=-1), dict(momentum=1.0),
                    dict(weight_decay=-1), dict(batch_size=1), dict(max_epochs=0),
                    dict(seed=-1), dict(num_workers=-1), dict(device="tpu")):
            with pytest.raises(ValueError):
                config(**bad)

    def test_defaults_match_felix_vgg_recipe(self):
        # Shared recipe keeps the three baselines comparable for transfer.
        # Construct directly so the helper's overrides cannot mask a default.
        cfg = TrainConfig(data_root="unused", output_dir="unused")
        assert (cfg.learning_rate, cfg.momentum, cfg.weight_decay) == (0.1, 0.9, 0.0005)
        assert (cfg.batch_size, cfg.max_epochs, cfg.seed) == (128, 100, 42)


class TestTrainingStep:
    def test_train_one_epoch_returns_finite_metrics(self, tiny_loader):
        torch.manual_seed(0)
        net = DenseNet121CIFAR10(pretrained=False)
        optimizer, _ = make_optimizer_scheduler(net, config())
        loss, accuracy = train_one_epoch(net, tiny_loader, optimizer, DEVICE)
        assert torch.isfinite(torch.tensor(loss))
        assert 0.0 <= accuracy <= 1.0

    def test_training_updates_weights(self, tiny_loader):
        torch.manual_seed(0)
        net = DenseNet121CIFAR10(pretrained=False)
        before = net.backbone.features.conv0.weight.detach().clone()
        optimizer, _ = make_optimizer_scheduler(net, config())
        train_one_epoch(net, tiny_loader, optimizer, DEVICE)
        assert not torch.equal(before, net.backbone.features.conv0.weight)

    def test_evaluate_restores_training_mode(self, model, tiny_loader):
        model.train()
        evaluate(model, tiny_loader, DEVICE)
        assert model.training
        model.eval()
        evaluate(model, tiny_loader, DEVICE)
        assert not model.training

    def test_evaluate_does_not_update_weights(self, model, tiny_loader):
        before = model.backbone.features.conv0.weight.detach().clone()
        evaluate(model, tiny_loader, DEVICE)
        assert torch.equal(before, model.backbone.features.conv0.weight)

    def test_evaluate_rejects_empty_loader(self, model):
        empty = DataLoader(TensorDataset(torch.empty(0, 3, 32, 32), torch.empty(0, dtype=torch.long)))
        with pytest.raises(ValueError, match="empty"):
            evaluate(model, empty, DEVICE)


class TestSeeding:
    def test_same_seed_gives_same_initialization(self):
        seed_everything(42)
        first = DenseNet121CIFAR10(pretrained=False).backbone.features.conv0.weight.detach().clone()
        seed_everything(42)
        second = DenseNet121CIFAR10(pretrained=False).backbone.features.conv0.weight.detach().clone()
        assert torch.equal(first, second)


class TestCheckpointRoundTrip:
    def _checkpoint(self, net, **overrides):
        # Must mirror what training/densenet.py actually writes: the wrapper's
        # own state_dict, whose keys carry a "backbone." prefix. Saving
        # net.backbone.state_dict() here instead would test a layout training
        # never produces and would hide a real load failure.
        payload = {
            "model_state_dict": net.state_dict(),
            "architecture": ARCHITECTURE,
            "input_contract": {"shape": [3, 32, 32], "range": [0.0, 1.0]},
        }
        payload.update(overrides)
        return payload

    def test_checkpoint_layout_matches_training_output(self, model):
        # Guards the prefix mismatch that load_trained_densenet must handle.
        keys = self._checkpoint(model)["model_state_dict"].keys()
        assert any(k.startswith("backbone.") for k in keys)
        assert "mean" in keys and "std" in keys

    def test_bare_backbone_state_dict_also_loads(self, tmp_path, model):
        path = tmp_path / "bare.pt"
        torch.save(self._checkpoint(model, model_state_dict=model.backbone.state_dict()), path)
        assert load_trained_densenet(path) is not None

    def test_round_trip_preserves_logits(self, tmp_path, model):
        path = tmp_path / "best.pt"
        torch.save(self._checkpoint(model), path)

        restored = load_trained_densenet(path)
        images = torch.rand(4, 3, 32, 32)
        with torch.no_grad():
            assert torch.equal(model.eval()(images), restored(images))

    def test_loaded_model_is_frozen_for_attacks(self, tmp_path, model):
        path = tmp_path / "best.pt"
        torch.save(self._checkpoint(model), path)
        restored = load_trained_densenet(path)
        assert not restored.training
        assert all(not p.requires_grad for p in restored.parameters())

    def test_freeze_false_leaves_model_trainable(self, tmp_path, model):
        path = tmp_path / "best.pt"
        torch.save(self._checkpoint(model), path)
        restored = load_trained_densenet(path, freeze=False)
        assert any(p.requires_grad for p in restored.parameters())

    def test_rejects_mismatched_architecture(self, tmp_path, model):
        path = tmp_path / "bad.pt"
        wrong = dict(ARCHITECTURE, growth_rate=32)
        torch.save(self._checkpoint(model, architecture=wrong), path)
        with pytest.raises(ValueError, match="growth_rate"):
            load_trained_densenet(path)

    def test_rejects_mismatched_input_contract(self, tmp_path, model):
        path = tmp_path / "bad.pt"
        torch.save(
            self._checkpoint(model, input_contract={"shape": [3, 36, 36], "range": [0.0, 1.0]}),
            path,
        )
        with pytest.raises(ValueError, match="input contract"):
            load_trained_densenet(path)


class TestResume:
    """Resumption is the recovery path for an interrupted Colab run."""

    @pytest.fixture
    def tiny_run(self, tmp_path, monkeypatch):
        """run_training wired to a few synthetic images and a fake data root."""
        import json

        import training.densenet as module

        data_root = tmp_path / "data"
        data_root.mkdir()
        (data_root / "provenance.json").write_text(json.dumps({"dataset_source": "synthetic"}))

        torch.manual_seed(0)
        images = torch.rand(8, 3, 32, 32)
        labels = torch.randint(0, 10, (8,))
        dataset = TensorDataset(images, labels)
        monkeypatch.setattr(module, "build_datasets", lambda root: (dataset, dataset))

        def run(output_dir, epochs, resume=False):
            cfg = TrainConfig(
                data_root=str(data_root), output_dir=str(output_dir), device="cpu",
                batch_size=4, max_epochs=epochs, num_workers=0, log_every=0,
            )
            return module.run_training(cfg, resume=resume)

        return run, tmp_path

    def test_writes_resumable_checkpoint_each_epoch(self, tiny_run):
        run, tmp_path = tiny_run
        out = tmp_path / "run"
        run(out, epochs=1)

        checkpoint = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        assert checkpoint["epoch"] == 0
        for key in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict",
                    "history", "best_accuracy"):
            assert key in checkpoint

    def test_resume_continues_instead_of_restarting(self, tiny_run, capsys):
        run, tmp_path = tiny_run
        out = tmp_path / "run"
        run(out, epochs=1)
        capsys.readouterr()

        _, history = run(out, epochs=3, resume=True)
        assert "Resuming from epoch 1" in capsys.readouterr().out
        # History carries the original epoch 0 plus the two new epochs.
        assert [entry["epoch"] for entry in history] == [0, 1, 2]

    def test_resume_without_checkpoint_starts_fresh(self, tiny_run, capsys):
        run, tmp_path = tiny_run
        _, history = run(tmp_path / "empty", epochs=1, resume=True)
        assert "starting from scratch" in capsys.readouterr().out
        assert [entry["epoch"] for entry in history] == [0]

    def test_resume_past_max_epochs_is_a_no_op(self, tiny_run, capsys):
        run, tmp_path = tiny_run
        out = tmp_path / "run"
        run(out, epochs=2)
        capsys.readouterr()

        _, history = run(out, epochs=2, resume=True)
        assert "Nothing to do" in capsys.readouterr().out
        assert [entry["epoch"] for entry in history] == [0, 1]

    def test_best_checkpoint_from_a_resumed_run_still_loads(self, tiny_run):
        run, tmp_path = tiny_run
        out = tmp_path / "run"
        run(out, epochs=1)
        run(out, epochs=2, resume=True)
        assert load_trained_densenet(out / "best.pt") is not None
