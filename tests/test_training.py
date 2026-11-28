from dataclasses import replace

import numpy as np
import pytest
import torch

from src.datasets.episodes import ALIGNMENT, DATASET_VERSION, EpisodeDataset, save_episode
from src.datasets.normalization import Normalization
from src.perception.geometry import GeometryConfig, GraphBuilder
from src.perception.rgbd import Observation
from src.policies.graph_recurrent import ModelConfig
from src.training.trainer import TrainConfig, Trainer, load_checkpoint
from src.utils.files import sha256, write_json

from test_geometry import frame


def test_train_validation_cache_checkpoint_and_exact_epoch_resume(tmp_path):
    root = tmp_path / "raw"
    graph = GraphBuilder(GeometryConfig(max_nodes=9, voxel_size_m=0.001))
    model = ModelConfig(graph_hidden=12, graph_layers=1, graph_readout=16, d_model=16, mamba_layers=1)
    settings = TrainConfig(epochs=1, batch_size=2, sequence_chunk=2)
    records = []
    camera = frame(np.full((5, 5), 0.2, dtype=np.float32))
    for index, (length, fill) in enumerate([(3, 1), (2, 3), (1, 100), (1, 200)]):
        path = root / f"episode_{index}.npz"
        samples = [Observation(camera, np.full(model.robot_dim, fill, np.float32)) for _ in range(length)]
        actions = [np.full(7, (step + 1) / 8, np.float32) for step in range(length)]
        save_episode(path, samples, actions)
        records.append({
            "path": path.name, "seed": index, "steps": length, "sha256": sha256(path),
            "split": ("train", "train", "validation", "test")[index],
        })
    manifest = {"version": DATASET_VERSION, "alignment": ALIGNMENT, "contract": {}, "episodes": records}
    write_json(root / "manifest.json", manifest)

    def dataset():
        return EpisodeDataset(root, tmp_path / "cache", graph, contract={}, robot_dim=model.robot_dim, action_dim=7)

    demos = dataset()
    np.testing.assert_allclose(Normalization.fit(demos).robot_mean, 1.8)
    training_indices = demos.splits["train"] + demos.splits["validation"]
    first_stats = demos.prepare(training_indices)
    assert first_stats["cache_hits"] == 0
    assert first_stats["frames"] == 6 and first_stats["nodes"] > 0 and first_stats["edges"] > 0
    assert demos.prepare(training_indices)["cache_hits"] == 3

    resumed, uninterrupted = tmp_path / "resumed", tmp_path / "uninterrupted"
    checkpoint_path = resumed / "last.pt"
    history = Trainer(demos, model, settings, resumed, {}).run()
    assert [item["epoch"] for item in history] == [1]
    first = load_checkpoint(checkpoint_path, torch.device("cpu"))
    assert first["optimizer_state"]["state"]
    settings = replace(settings, epochs=2)
    history = Trainer(demos, model, settings, resumed, {}).run(checkpoint_path)
    assert [item["epoch"] for item in history] == [1, 2]
    result = Trainer(demos, model, settings, uninterrupted, {}).run()
    assert history == result
    final = load_checkpoint(checkpoint_path, torch.device("cpu"))
    expected = load_checkpoint(uninterrupted / "last.pt", torch.device("cpu"))
    for name, tensor in final["model_state"].items():
        torch.testing.assert_close(tensor, expected["model_state"][name], atol=0, rtol=0)
    for prefix in ("graph_encoder.", "controller."):
        assert any(
            not torch.equal(first["model_state"][name], tensor)
            for name, tensor in final["model_state"].items() if name.startswith(prefix)
        )
    assert not demos._cache_path(demos.splits["test"][0]).exists()

    records[2]["seed"] = 0
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ValueError, match="duplicate"):
        dataset()


def test_early_stopping_restores_patience_on_resume(tmp_path, monkeypatch):
    class Dataset:
        contract = {}
        manifest_sha256 = "test"
        graph_builder = GraphBuilder(GeometryConfig())
        splits = {"train": [0], "validation": [1], "test": [2]}
        records = [{"seed": seed} for seed in range(3)]

        def labels(self, index):
            assert index == 0
            return np.zeros((1, 25), np.float32), np.zeros((1, 7), np.float32)

        def prepare(self, indices, *, workers):
            assert indices == [0, 1]
            return {}

    def epoch(self, model, indices, stats, optimizer=None):
        assert indices == ([0] if optimizer else [1])
        return 1.0

    monkeypatch.setattr(Trainer, "_epoch", epoch)
    device = torch.device("cpu")
    settings = TrainConfig(epochs=2, early_stopping_patience=2)
    model = ModelConfig(graph_hidden=8, graph_readout=8, d_model=8)
    output = tmp_path / "checkpoints"
    assert len(Trainer(Dataset(), model, settings, output, {}).run()) == 2
    settings = replace(settings, epochs=None)
    last = output / "last.pt"
    assert len(Trainer(Dataset(), model, settings, output, {}).run(last)) == 3
    assert load_checkpoint(last, device)["stopped_early"]
    assert load_checkpoint(output / "best.pt", device)["epoch"] == 1
