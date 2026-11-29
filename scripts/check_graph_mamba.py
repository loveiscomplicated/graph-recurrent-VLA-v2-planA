"""Verify the shared environment and, with explicit settings, one Plan A update and step."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
import yaml

from data_collection.episode_dataset import file_sha256
from data_collection.graph_mamba_episodes import load_graph_episode, open_expert_episodes
from data_collection.storage import write_json
from envs.maniskill import make_peg_insertion_env
from envs.maniskill.peg_insertion import _camera_configs_with_defaults
from evaluation.graph_mamba import main_camera, measured_robot15, policy_step, reset_episode
from recurrent.common import CONTROL_MODE
from recurrent.graph_mamba import GraphMambaPolicy, OnlineGraphMamba
from recurrent.surface_mamba import compute_normalization, normalize_episode
from training.graph_mamba import load_checkpoint, save_checkpoint, train_step
from training.surface_mamba_controller import _build_optimizer


def check_environment(env, seed):
    task = env.unwrapped
    observation, _ = env.reset(seed=seed)
    camera = main_camera(observation)
    robot = measured_robot15(env)
    expected = _camera_configs_with_defaults(None)["base_camera"]
    height, width = expected["height"], expected["width"]
    assert camera["rgb"].shape == (height, width, 3) and camera["rgb"].dtype == np.uint8
    assert camera["depth"].shape == (height, width, 1) and camera["depth"].dtype == np.int16
    pose = expected["pose"].to_transformation_matrix()[0].cpu().numpy()
    expected_gl = pose.copy()
    expected_gl[:3, :3] = np.column_stack((-pose[:3, 1], pose[:3, 2], -pose[:3, 0]))
    focal = height / (2 * np.tan(expected["fov"] / 2))
    np.testing.assert_allclose(camera["intrinsic_cv"],
                               [[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], atol=1e-6)
    np.testing.assert_allclose(camera["cam2world_gl"], expected_gl, atol=1e-6)
    cv_to_gl = np.diag([1, -1, -1, 1])
    np.testing.assert_allclose(camera["extrinsic_cv"] @ expected_gl @ cv_to_gl, np.eye(4)[:3], atol=1e-6)
    assert task.control_mode == CONTROL_MODE and task.num_envs == 1
    assert env.action_space.shape in ((7,), (1, 7))
    assert task.agent.uid == "panda_wristcam"
    controllers = task.agent.controller.controllers
    assert tuple(controllers) == ("arm", "gripper")
    assert controllers["arm"].action_space.shape == (6,)
    assert controllers["gripper"].action_space.shape == (1,)
    again, _ = env.reset(seed=seed)
    repeated = main_camera(again)
    for key in camera:
        np.testing.assert_array_equal(repeated[key], camera[key])
    np.testing.assert_array_equal(measured_robot15(env), robot)
    evidence = {
        "environment": task.spec.id,
        "seed": seed,
        "robot": task.agent.uid,
        "control_mode": task.control_mode,
        "action_space_shape": list(env.action_space.shape),
        "controllers": {key: type(value).__name__ for key, value in controllers.items()},
        "sim_backend": task.backend.sim_backend,
        "render_backend": task.backend.render_backend,
        "sim_frequency": task.sim_freq,
        "control_frequency": task.control_freq,
        "same_seed_reset_identical": True,
        "camera": {key: value.tolist() for key, value in camera.items() if key not in {"rgb", "depth"}},
        "camera_shape": list(camera["depth"].shape),
        "depth_format": str(camera["depth"].dtype) + " mm",
        "vertical_fov_degrees": float(np.rad2deg(expected["fov"])),
        "factory_sha256": file_sha256(Path("envs/maniskill/peg_insertion.py")),
    }
    return camera, evidence


def update_measurements(module, before):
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


def check_graph_mamba(env, camera, args, identity):
    episodes, alignment = open_expert_episodes(args.dataset, {args.episode})
    episode, = episodes
    graph_settings = {"max_nodes": args.max_nodes, "neighbors": args.neighbors}
    data = load_graph_episode(episode, camera, alignment=alignment, smoke_steps=args.steps,
                              **graph_settings)
    stats = compute_normalization([(data.robot, data.raw_actions)])
    model = GraphMambaPolicy()
    inherited = yaml.safe_load(Path("recurrent/configs/surface_mamba/train.yaml").read_text())
    training = inherited["training"]
    optimizer = _build_optimizer(model, training)
    modules = {"gnn": model.gnn, "mamba": model.mamba}
    before = {name: [p.detach().clone() for p in module.parameters()] for name, module in modules.items()}
    loss, norm = train_step(model, optimizer, [data], stats, gradient_clip_norm=training["gradient_clip_norm"])
    identity.update({
        "graph": graph_settings,
        "dataset": str(args.dataset.resolve()),
        "manifest_sha256": file_sha256(args.dataset / "manifest.json"),
        "episode": episode.identity,
        "episode_seed": episode.seed,
        "action_alignment": alignment,
        "training_steps": 1,
        "batch_size": 1,
        "sequence_frames": len(data.graphs),
        "normalization": {key: value.tolist() for key, value in stats.items()},
        "optimizer": training["optimizer"],
        "gradient_clip_norm": training["gradient_clip_norm"],
        "model": {"gnn_hidden": model.gnn.hidden, "gnn_layers": len(model.gnn.layers),
                  "mamba": inherited["model"], "mamba_input": model.mamba.encoder.in_features},
        "parameter_count": {name: sum(p.numel() for p in module.parameters()) for name, module in modules.items()},
        "loss": float(loss),
        "unclipped_gradient_l2": float(norm),
        "joint_update": {name: update_measurements(module, before[name]) for name, module in modules.items()},
    })
    path = args.output / "smoke.pt"
    save_checkpoint(path, model, optimizer, stats, identity)
    restored, restored_stats, _, _ = load_checkpoint(path, torch.device("cpu"))
    robot, _, _ = normalize_episode(data.robot, data.raw_actions, stats)
    robot = torch.from_numpy(robot)[None]
    with torch.no_grad():
        prediction, _ = model([data.graphs], robot)
        readback, _ = restored([data.graphs], robot)
    torch.testing.assert_close(prediction, readback, rtol=0, atol=0)
    assert prediction.shape == (1, len(data.graphs), 7) and torch.isfinite(prediction).all()
    controller = OnlineGraphMamba(restored, restored_stats)
    observation = reset_episode(env, controller, seed=args.seed)
    graph, action, (after, reward, terminated, truncated, _) = policy_step(
        env, observation, controller, **graph_settings,
    )
    assert action.shape == (7,) and np.isfinite(action).all() and controller.state is not None
    assert tuple(after["sensor_data"]["base_camera"]["depth"].shape) == (1, *camera["depth"].shape)
    xyz_camera = graph.xyz_world.numpy() @ camera["extrinsic_cv"][:, :3].T + camera["extrinsic_cv"][:, 3]
    uvw = xyz_camera @ camera["intrinsic_cv"].T
    uv = np.rint(uvw[:, :2] / uvw[:, 2:]).astype(int)
    depth_error = np.abs(xyz_camera[:, 2] * 1000 - camera["depth"][uv[:, 1], uv[:, 0], 0])
    assert len(depth_error) > 0 and depth_error.max() < 0.1
    with torch.no_grad():
        latent = restored.gnn(graph)
    assert latent.shape == (128,) and torch.isfinite(latent).all()
    assert graph.edge_features.isfinite().all()
    identity.update({
        "checkpoint_sha256": file_sha256(path),
        "checkpoint_forward_max_abs": float((prediction - readback).abs().max()),
        "action_prediction_shape": list(prediction.shape),
        "inference": {
            "node_shape": list(graph.xyz_world.shape), "edge_shape": list(graph.edge_features.shape),
            "valid_depth_pixels": graph.valid_depth_pixels, "depth_pixels": graph.depth_pixels,
            "latent_shape": list(latent.shape), "max_depth_roundtrip_error_mm": float(depth_error.max()),
            "action": action.tolist(), "reward": float(reward.item()),
            "terminated": bool(terminated.item()), "truncated": bool(truncated.item()), "steps": 1,
        },
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--episode")
    parser.add_argument("--max-nodes", type=int)
    parser.add_argument("--neighbors", type=lambda value: None if value == "complete" else int(value),
                        default=argparse.SUPPRESS)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    smoke_args = (args.dataset, args.episode, args.max_nodes, args.steps)
    if any(value is not None for value in smoke_args) or hasattr(args, "neighbors"):
        if any(value is None for value in smoke_args) or not hasattr(args, "neighbors"):
            parser.error("the joint smoke requires --dataset, --episode, --max-nodes, --neighbors and --steps")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    identity = {
        "run_id": args.output.name, "torch_version": str(torch.__version__),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], text=True).splitlines(),
    }
    env = make_peg_insertion_env(obs_mode="rgb+depth", control_mode=CONTROL_MODE)
    try:
        camera, evidence = check_environment(env, args.seed)
        identity.update(evidence)
        write_json(args.output / "environment.json", identity)
        if args.dataset is not None:
            check_graph_mamba(env, camera, args, identity)
            write_json(args.output / "smoke.json", identity)
    finally:
        env.close()
    print(json.dumps({key: value for key, value in identity.items() if key != "git_status"}, indent=2))


if __name__ == "__main__":
    main()
