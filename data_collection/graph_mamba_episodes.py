"""Read Main-camera BC sequences from the original committed episode formats."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from data_collection.episode_dataset import Episode, read_camera_arrays, read_episodes
from graph.scene_geometry import SceneGraph, scene_graph
from recurrent.surface_state import robot15_from_values


MAIN_CAMERA = "base_camera"


@dataclass(frozen=True)
class GraphEpisode:
    graphs: list[SceneGraph]
    robot: np.ndarray
    raw_actions: np.ndarray


def open_expert_episodes(root, paths, *, manifest_name="manifest.json"):
    """Open explicitly selected episodes and validate the recorded controller/layout."""
    root = Path(root)
    paths = set(paths)
    if not paths:
        raise ValueError("Select at least one manifest-listed expert episode")
    manifest = json.loads((root / manifest_name).read_text())
    entries = [row for row in manifest["episodes"] if row["path"] in paths]
    effective_config = manifest.get("effective_config", {})
    if "control_mode" in effective_config:
        control_mode = effective_config["control_mode"]
        if any(row.get("mode") != "expert" for row in entries):
            raise ValueError("Mixed collection requires explicitly selected expert episodes")
        alignment = "current"
    else:
        config = json.loads((root / "config.json").read_text())
        metadata = config["metadata"]
        control_mode = metadata["control_mode"]
        if not metadata.get("policy") or not config["save_step_gt"]:
            raise ValueError("Collection needs a recorded expert policy and per-step Robot15 data")
        alignment = "next"
    if control_mode != "pd_ee_delta_pose":
        raise ValueError(f"Expected pd_ee_delta_pose expert action metadata, got {control_mode!r}")
    return read_episodes(root, manifest_name, episode_paths=paths), alignment


def _check_calibration(camera, expected, path):
    for field in ("intrinsic_cv", "extrinsic_cv"):
        if camera[field].shape != expected[field].shape or not np.allclose(
            camera[field], expected[field], rtol=0, atol=1e-6,
        ):
            raise ValueError(f"Frame {path}: {field} differs from the factory Main camera")


def _read_action(frame, path):
    action = frame["action"]
    if action.shape not in ((7,), (1, 7)) or action.dtype != np.float32 or not np.isfinite(action).all():
        raise ValueError(f"Frame {path}: expected original finite float32 Action7")
    return action.reshape(7)


def load_graph_episode(
    episode: Episode, expected_camera, *, alignment, max_nodes, neighbors, smoke_steps=None,
):
    """Align action t with graph/Robot15 at t and retain the original commands."""
    if alignment not in {"current", "next"}:
        raise ValueError("Expected the collector's current- or next-frame action layout")
    steps = len(episode.frames) - 1
    if smoke_steps is not None:
        if smoke_steps < 1:
            raise ValueError("smoke_steps must be positive")
        steps = min(steps, smoke_steps)
    if steps < 1:
        raise ValueError(f"Episode {episode.identity} has no transitions")

    graphs, robots, actions = [], [], []
    for index, path in enumerate(episode.frames[:steps + 1]):
        with np.load(path, allow_pickle=False) as frame:
            camera = read_camera_arrays(frame, path, MAIN_CAMERA)
            _check_calibration(camera, expected_camera, path)
            if alignment == "current":
                expected_valid = index < len(episode.frames) - 1
                marker = frame["action_valid"]
                if marker.shape != () or marker.dtype != np.bool_ or bool(marker) != expected_valid:
                    raise ValueError(f"Frame {path}: invalid current-frame action marker")
                if index < steps:
                    actions.append(_read_action(frame, path))
            else:
                if "action_valid" in frame or ("action" in frame) != (index > 0):
                    raise ValueError(f"Frame {path}: invalid next-frame action layout")
                if index > 0:
                    actions.append(_read_action(frame, path))
            if index < steps:
                robots.append(robot15_from_values(*[
                    frame[f"ground_truth/{name}"][0]
                    for name in ("ee_pose", "left_fingertip_pos", "right_fingertip_pos", "gripper_qpos")
                ]))
                graphs.append(scene_graph(
                    camera["depth"], camera["intrinsic_cv"], camera["extrinsic_cv"],
                    max_nodes=max_nodes, neighbors=neighbors,
                ))
    return GraphEpisode(graphs, np.stack(robots), np.stack(actions))
