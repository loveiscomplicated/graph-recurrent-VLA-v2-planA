from dataclasses import replace

import numpy as np
import pytest

from scripts.run_utils import Experiment
from src.perception.geometry import GeometryConfig, GraphBuilder
from src.perception.rgbd import RGBDFrame, validate_camera_profile


def frame(depth):
    height, width = depth.shape
    intrinsic = np.array([[40, 0, width // 2], [0, 40, height // 2], [0, 0, 1]], np.float32)
    return RGBDFrame(np.zeros((height, width, 3), np.uint8), depth, intrinsic, np.eye(4, dtype=np.float32))


def test_world_projection_normals_and_directed_edges():
    sample = frame(np.full((5, 5), 0.5, np.float32))
    transform = np.array([[0, -1, 0, 0.1], [1, 0, 0, -0.2], [0, 0, 1, 0.3]], np.float32)
    sample = replace(sample, world_to_camera_cv=transform)
    config = GeometryConfig(
        max_nodes=25, neighbors=3, voxel_size_m=0.002,
        workspace_min=(-1, -1, -1), workspace_max=(1, 1, 1),
    )
    graph = GraphBuilder(config)(sample)
    assert graph.nodes.shape == (25, 7)
    world = graph.nodes[:, :3]
    camera = world @ transform[:, :3].T + transform[:, 3]
    projected = camera @ sample.intrinsic_cv.T
    projected = projected[:, :2] / projected[:, 2:]
    np.testing.assert_allclose(camera[:, 2], 0.5, atol=1e-6)
    np.testing.assert_allclose(world[:, 2], 0.2, atol=1e-6)
    np.testing.assert_allclose(projected, np.round(projected), atol=1e-5)
    assert len(np.unique(np.round(projected), axis=0)) == 25
    observed = graph.nodes[:, 6].astype(bool)
    assert observed.sum() == 9
    np.testing.assert_allclose(graph.nodes[observed, 3:6], np.tile([0, 0, -1], (9, 1)), atol=1e-6)
    assert (graph.nodes[~observed, 3:6] == 0).all()
    sender, receiver = graph.edge_index
    assert len(sender) == 3 * 25
    assert (sender != receiver).all()
    np.testing.assert_array_equal(np.bincount(receiver), np.full(25, 3))
    np.testing.assert_allclose(graph.edges[:, :3], world[sender] - world[receiver])
    np.testing.assert_allclose(graph.edges[:, 3], np.linalg.norm(graph.edges[:, :3], axis=1))


def test_sparse_invalid_cropped_and_resolution_mismatch():
    builder = GraphBuilder(GeometryConfig(max_nodes=4, voxel_size_m=0.001))
    depths = np.array([[np.nan, np.inf, -1], [0.0, 0.3, 2.5]], np.float32)
    single = builder(frame(depths))
    assert single.nodes.shape == (1, 7)
    assert single.edge_index.shape == (2, 0)
    assert single.edges.shape == (0, 4)
    assert single.nodes[0, -1] == 0
    empty = builder(frame(np.full((3, 3), 0.9, np.float32)))
    assert empty.nodes.shape == (0, 7)
    plane = frame(np.full((8, 8), 0.2, np.float32))
    capped = builder(plane)
    assert capped.nodes.shape == (4, 7)
    np.testing.assert_array_equal(capped.nodes, builder(plane).nodes)
    with pytest.raises(ValueError, match="aligned"):
        builder(replace(plane, rgb=np.empty((2, 2, 3))))
    with pytest.raises(ValueError, match="calibration"):
        builder(replace(plane, world_to_camera_cv=np.zeros((3, 4))))


def test_invalid_configuration(tmp_path):
    config = tmp_path / "invalid.yaml"
    config.write_text("geometry: {max_nodes: 0}")
    with pytest.raises(ValueError, match="max_nodes"):
        Experiment(config)
    config.write_text("model: {robot_dim: 15}")
    with pytest.raises(ValueError, match="robot_dim"):
        Experiment(config)


def test_camera_profile_rejects_a_different_camera():
    from src.envs.config import SHARED_CAMERA_EYE, SHARED_CAMERA_TARGET, EnvConfig

    eye = np.asarray(SHARED_CAMERA_EYE)
    forward = np.asarray(SHARED_CAMERA_TARGET) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])
    transform = np.column_stack((rotation, -rotation @ eye))
    camera = RGBDFrame(
        np.zeros((128, 128, 3), np.uint8),
        np.ones((128, 128), np.float32),
        np.array([[64, 0, 64], [0, 64, 64], [0, 0, 1]], np.float32),
        transform,
    )
    validate_camera_profile(camera, "shared_peg_v1")
    moved = transform.copy()
    moved[0, 3] += 0.1
    with pytest.raises(ValueError, match="camera calibration"):
        validate_camera_profile(replace(camera, world_to_camera_cv=moved), "shared_peg_v1")
    with pytest.raises(ValueError, match="fixes"):
        EnvConfig(camera_profile="shared_peg_v1", sensor_configs={"base_camera": {"fov": 1.0}})
