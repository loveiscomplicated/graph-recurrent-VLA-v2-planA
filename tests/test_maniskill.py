import json

import numpy as np
import pytest
import torch

from src.datasets.normalization import Normalization
from src.envs.config import EnvConfig
from src.perception.geometry import GeometryConfig, GraphBuilder
from src.policies.graph_recurrent import GraphRecurrentPolicy, ModelConfig
from src.policies.streaming import StreamingPolicy


@pytest.mark.simulator
def test_real_rgbd_rollout_and_episode_reset(tmp_path):
    pytest.importorskip("mani_skill")
    pytest.importorskip("pinocchio")
    from src.envs.maniskill.adapter import PandaBenchmark
    from src.evaluation.evaluator import EvaluationConfig, Evaluator

    torch.set_num_threads(1)
    torch.manual_seed(0)
    benchmark = PandaBenchmark(EnvConfig(
        horizon=3, camera_profile="shared_peg_v1",
        sensor_configs={"base_camera": {"width": 128, "height": 128}},
    ))
    graph_builder = GraphBuilder(GeometryConfig(max_nodes=32))
    config = ModelConfig(graph_hidden=12, graph_layers=1, graph_readout=16, d_model=16)
    policy = StreamingPolicy(GraphRecurrentPolicy(config), graph_builder, Normalization.identity(25))
    env = benchmark.make_env()
    try:
        raw, _ = env.reset(seed=5)
        sample = benchmark.observe(raw)
        raw["extra"]["box_hole_pose"] = np.full((1, 7), np.nan)
        np.testing.assert_array_equal(benchmark.observe(raw).robot, sample.robot)
        assert sample.camera.rgb.shape == (128, 128, 3)
        assert sample.camera.depth_m.shape == (128, 128)
        first = policy.act(sample)
        assert first.action.shape == (7,) and np.isfinite(first.action).all()
        assert 0 < first.nodes <= 32 and first.edges > 0
        policy.act(sample)
        policy.reset()
        np.testing.assert_array_equal(policy.act(sample).action, first.action)
    finally:
        env.close()
    output = tmp_path / "rollout.json"
    result = Evaluator(benchmark, policy, EvaluationConfig(episodes=2), output, {"untrained": True}).run()
    assert [row["steps"] for row in result["episodes"]] == [3, 3]
    assert all(row["truncated"] for row in result["episodes"])
    assert result["metrics"]["empty_graphs"] == 0
    assert json.loads(output.read_text()) == result
