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
    for index, (length, fill) in enumerate([(3, 1), (2, 3), (1, 100)]):
        path = root / f"episode_{index}.npz"
        samples = [Observation(camera, np.full(model.robot_dim, fill, np.float32)) for _ in range(length)]
        actions = [np.full(7, (step + 1) / 8, np.float32) for step in range(length)]
        save_episode(path, samples, actions)
        records.append({
            "path": path.name, "seed": index, "steps": length, "sha256": sha256(path),
            "split": "validation" if index == 2 else "train",
        })
    manifest = {"version": DATASET_VERSION, "alignment": ALIGNMENT, "contract": {}, "episodes": records}
    write_json(root / "manifest.json", manifest)

    def dataset():
        return EpisodeDataset(root, tmp_path / "cache", graph, contract={}, robot_dim=model.robot_dim, action_dim=7)

    demos = dataset()
    np.testing.assert_allclose(Normalization.fit(demos).robot_mean, 1.8)
    first_stats = demos.prepare()
    assert first_stats["cache_hits"] == 0
    assert first_stats["frames"] == 6 and first_stats["nodes"] > 0 and first_stats["edges"] > 0
    assert demos.prepare()["cache_hits"] == 3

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

    records[2]["seed"] = 0
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ValueError, match="duplicate"):
        dataset()
