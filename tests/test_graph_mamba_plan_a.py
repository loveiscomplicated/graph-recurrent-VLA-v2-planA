from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from data_collection.episode_dataset import Episode
from data_collection.graph_mamba_episodes import GraphEpisode, load_graph_episode
from data_collection.storage import save_frame
from graph.scene_geometry import scene_graph
from recurrent.graph_mamba import GraphMambaPolicy, OnlineGraphMamba
from recurrent.surface_mamba import compute_normalization, decode_action, normalize_episode
from training.graph_mamba import load_checkpoint, save_checkpoint, train_step
from training.surface_mamba_controller import _build_optimizer


def test_geometry_and_empty_graph():
    depth = np.array([[1000, -1, 0], [0, 2000, 3000]], dtype=np.int16)
    intrinsic = np.diag([2, 2, 1])
    extrinsic = np.column_stack((np.eye(3), [1, 2, 0]))
    graph = scene_graph(depth, intrinsic, extrinsic, max_nodes=4, neighbors=None)
    assert graph.valid_depth_pixels == 3 and graph.depth_pixels == 6
    torch.testing.assert_close(graph.xyz_world, torch.tensor([
        [-1, -2, 1], [0, -1, 2], [2, -0.5, 3],
    ]))
    assert graph.edge_index.shape == (2, 6)
    src, dst = graph.edge_index
    assert (src != dst).all()
    torch.testing.assert_close(graph.edge_features[:, :3], graph.xyz_world[src] - graph.xyz_world[dst])
    torch.testing.assert_close(graph.edge_features[:, 3], graph.edge_features[:, :3].norm(dim=-1))
    sparse = scene_graph(depth, intrinsic, extrinsic, max_nodes=2, neighbors=1)
    assert sparse.xyz_world.shape == (2, 3) and sparse.edge_features.shape == (2, 4)
    empty = scene_graph(np.zeros_like(depth), intrinsic, extrinsic, max_nodes=4, neighbors=None)
    assert empty.xyz_world.shape == (0, 3) and empty.edge_features.shape == (0, 4)
    encoder = GraphMambaPolicy().gnn
    assert torch.isfinite(encoder(graph)).all()
    torch.testing.assert_close(encoder(empty), torch.zeros(128))


@pytest.mark.parametrize("alignment", ["next", "current"])
def test_original_action_alignment(tmp_path, alignment):
    intrinsic = np.eye(3, dtype=np.float32)
    extrinsic = np.eye(4, dtype=np.float32)[:3]
    expected = {"intrinsic_cv": intrinsic, "extrinsic_cv": extrinsic}
    paths = []
    for index in range(3):
        depth = np.zeros((1, 512, 512, 1), dtype=np.int16)
        depth[0, 0, 0, 0] = (index + 1) * 1000
        observation = {
            "sensor_data": {"base_camera": {"depth": depth, "rgb": np.zeros((1, 512, 512, 3), np.uint8)}},
            "sensor_param": {"base_camera": {key: value[None] for key, value in expected.items()}},
        }
        # Deliberately omit all object annotations, even though the legacy container is named GT.
        state = {
            "ee_pose": np.array([[index, 0, 0, 1, 0, 0, 0]]),
            "left_fingertip_pos": np.array([[index, 1, 0]]),
            "right_fingertip_pos": np.array([[index, -1, 0]]),
            "gripper_qpos": np.array([[0.01, 0.02]]),
        }
        if alignment == "next":
            extra = {"action": np.full((1, 7), index, np.float32)} if index else {}
        else:
            extra = {"action": np.full(7, index + 1, np.float32), "action_valid": index < 2}
        paths.append(tmp_path / f"frame_{index:06d}.npz")
        save_frame(paths[-1], observation, ground_truth=state, **extra)
    episode = Episode("test", 0, tuple(paths))
    sequence = load_graph_episode(episode, expected, alignment=alignment, max_nodes=2, neighbors=None)
    np.testing.assert_array_equal(sequence.robot[:, 0], [0, 1])
    np.testing.assert_array_equal(sequence.raw_actions, np.repeat([[1], [2]], 7, axis=1))
    np.testing.assert_array_equal([graph.xyz_world[0, 2] for graph in sequence.graphs], [1, 2])
    with pytest.raises(ValueError, match="differs from the factory Main camera"):
        load_graph_episode(episode, {**expected, "extrinsic_cv": extrinsic + 1},
                           alignment=alignment, max_nodes=2, neighbors=None)


def _update_measurements(module, before):
    grads = [param.grad for param in module.parameters() if param.grad is not None]
    delta = [param.detach() - start for param, start in zip(module.parameters(), before, strict=True)]
    result = {
        "tensors_with_gradient": len(grads),
        "nonzero_gradient_entries": sum(int(x.count_nonzero()) for x in grads),
        "post_clip_gradient_l2": float(torch.cat([x.flatten() for x in grads]).norm()),
        "updated_parameter_entries": sum(int(x.count_nonzero()) for x in delta),
        "update_l2": float(torch.cat([x.flatten() for x in delta]).norm()),
    }
    assert all(value > 0 and np.isfinite(value) for value in result.values())
    return result


def test_joint_bc_and_streaming(tmp_path):
    torch.manual_seed(0)
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    intrinsic = np.eye(3)
    extrinsic = np.eye(4)[:3]
    graphs = [
        scene_graph(depth, intrinsic, extrinsic, max_nodes=4, neighbors=None)
        for depth in (
            np.array([[500, 600], [700, 800]], np.int16),
            np.array([[500, 0], [700, 800]], np.int16),
            np.array([[0, 0], [0, 0]], np.int16),
        )
    ]
    robot = rng.normal(size=(3, 15)).astype(np.float32)
    action = rng.uniform(-1, 1, size=(3, 7)).astype(np.float32)
    episodes = [GraphEpisode(graphs, robot, action), GraphEpisode(graphs[1:2], robot[1:2], action[1:2])]
    stats = compute_normalization([(ep.robot, ep.raw_actions) for ep in episodes])
    model = GraphMambaPolicy()
    config = yaml.safe_load(Path("recurrent/configs/surface_mamba/train.yaml").read_text())["training"]
    optimizer = _build_optimizer(model, config)
    modules = {"gnn": model.gnn, "mamba": model.mamba}
    before = {name: [p.detach().clone() for p in mod.parameters()] for name, mod in modules.items()}
    loss, norm = train_step(model, optimizer, episodes, stats, gradient_clip_norm=config["gradient_clip_norm"])
    print("synthetic loss", float(loss), "unclipped gradient norm", float(norm))
    for name, module in modules.items():
        print(name, sum(p.numel() for p in module.parameters()), _update_measurements(module, before[name]))

    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, optimizer, stats, {"purpose": "synthetic smoke"})
    restored, restored_stats, optimizer_state, _ = load_checkpoint(path, torch.device("cpu"))
    assert optimizer_state["state"]
    normalized_robot = torch.from_numpy(normalize_episode(robot, action, stats)[0])[None]
    model.eval()
    with torch.no_grad():
        sequence, _ = model([graphs], normalized_robot)
        checkpoint_sequence, _ = restored([graphs], normalized_robot)
        singleton, _ = model([[graphs[1]]], normalized_robot[:, 1:2])
        grouped_robot = torch.cat((normalized_robot, torch.zeros_like(normalized_robot)))
        grouped_robot[1, 0] = normalized_robot[0, 1]
        batch_prediction, _ = model([graphs, [graphs[1]]], grouped_robot)
    assert sequence.shape == (1, 3, 7) and torch.isfinite(sequence).all()
    torch.testing.assert_close(sequence, checkpoint_sequence, rtol=0, atol=0)
    torch.testing.assert_close(batch_prediction[1, 0], singleton[0, 0])

    with torch.no_grad():
        state = None
        streamed = []
        for t, graph in enumerate(graphs):
            prediction, state = model([[graph]], normalized_robot[:, t:t + 1], state)
            streamed.append(prediction)
        streamed = torch.cat(streamed, dim=1)
    torch.testing.assert_close(streamed, sequence)
    print("sequence/streaming maximum absolute error", float((streamed - sequence).abs().max()))
    controller = OnlineGraphMamba(restored, restored_stats)
    for graph, measurement, prediction in zip(graphs, robot, sequence[0], strict=True):
        np.testing.assert_allclose(controller.act(graph, measurement),
                                   decode_action(prediction.numpy(), stats), atol=1e-6)
    controller.reset()
    assert controller.state is None
    np.testing.assert_allclose(controller.act(graphs[1], robot[1]),
                               decode_action(singleton[0, 0].numpy(), stats), atol=1e-6)

    # The last timestep alone must still differentiate into the first observation.
    differentiable_robot = normalized_robot.clone().requires_grad_()
    prediction, state = model([graphs], differentiable_robot)
    gradient, = torch.autograd.grad(prediction[:, -1].sum(), differentiable_robot)
    print("earliest robot gradient L2 from final timestep", float(gradient[0, 0].norm()))
    assert gradient[0, 0].count_nonzero() and state[0][1].requires_grad
