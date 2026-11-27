"""Build a sparse 3D graph from a single calibrated depth observation."""
from dataclasses import dataclass

import numpy as np

from .rgbd import RGBDFrame, backproject

NODE_DIM = 7
EDGE_DIM = 4
GRAPH_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class GeometryConfig:
    max_nodes: int = 192
    neighbors: int = 8
    voxel_size_m: float = 0.012
    min_depth_m: float = 0.05
    max_depth_m: float = 2.0
    normal_jump_m: float = 0.025
    workspace_min: tuple[float, float, float] = (-0.34, -0.48, -0.025)
    workspace_max: tuple[float, float, float] = (0.42, 0.48, 0.50)

    def __post_init__(self):
        if type(self.max_nodes) is not int or type(self.neighbors) is not int:
            raise ValueError("max_nodes and neighbors must be integers")
        if min(self.max_nodes, self.neighbors) < 1:
            raise ValueError("max_nodes and neighbors must be positive")
        scales = (self.voxel_size_m, self.min_depth_m, self.max_depth_m, self.normal_jump_m)
        if not np.isfinite(scales).all() or min(scales) <= 0:
            raise ValueError("Voxel size, depth limits and normal jump must be finite and positive")
        if self.min_depth_m >= self.max_depth_m:
            raise ValueError("Expected min_depth_m < max_depth_m")
        for key in ("workspace_min", "workspace_max"):
            bound = tuple(float(value) for value in getattr(self, key))
            if len(bound) != 3 or not np.isfinite(bound).all():
                raise ValueError(f"{key} must contain three finite values")
            object.__setattr__(self, key, bound)
        if np.any(np.asarray(self.workspace_min) >= self.workspace_max):
            raise ValueError("Each workspace lower bound must be below its upper bound")


@dataclass(frozen=True)
class GeometricGraph:
    nodes: np.ndarray      # [N, 7]: world xyz, world normal xyz, measured-normal mask
    edge_index: np.ndarray # [2, E]: sender, receiver
    edges: np.ndarray      # [E, 4]: sender minus receiver xyz, distance


def _sample(points: np.ndarray, config: GeometryConfig) -> np.ndarray:
    cells = np.floor(points / config.voxel_size_m)
    centers = (cells + 0.5) * config.voxel_size_m
    distance = np.square(points - centers).sum(axis=1)
    order = np.lexsort((distance, cells[:, 2], cells[:, 1], cells[:, 0]))
    _, first = np.unique(cells[order], return_index=True, axis=0)
    representatives = order[first]
    if len(representatives) <= config.max_nodes:
        return representatives

    candidates = points[representatives]
    nearest = np.square(candidates - candidates.mean(axis=0)).sum(axis=1)
    selected = np.empty(config.max_nodes, dtype=np.int64)
    index = int(nearest.argmax())
    for step in range(config.max_nodes):
        selected[step] = index
        distance = np.square(candidates - candidates[index]).sum(axis=1)
        nearest = distance if step == 0 else np.minimum(nearest, distance)
        nearest[selected[:step + 1]] = -1
        index = int(nearest.argmax())
    return representatives[selected]


def _normals(xyz, depth, valid_depth, row, col, max_jump):
    height, width = depth.shape
    interior = (row > 0) & (row < height - 1) & (col > 0) & (col < width - 1)
    normals = np.zeros((len(row), 3), dtype=np.float32)
    r, c = row[interior], col[interior]
    neighbor_r = np.stack((r, r, r - 1, r + 1))
    neighbor_c = np.stack((c - 1, c + 1, c, c))
    consistent = valid_depth[neighbor_r, neighbor_c].all(axis=0)
    jump = np.abs(depth[neighbor_r, neighbor_c] - depth[r, c])
    consistent &= (jump <= max_jump).all(axis=0)
    r, c = r[consistent], c[consistent]
    horizontal = xyz[r, c + 1] - xyz[r, c - 1]
    vertical = xyz[r + 1, c] - xyz[r - 1, c]
    normal = np.cross(horizontal, vertical)
    length = np.linalg.norm(normal, axis=1)
    observed = length > 1e-10
    normal = normal[observed] / length[observed, None]
    # Resolve the sign using the camera origin, irrespective of surface orientation.
    flip = (normal * xyz[r[observed], c[observed]]).sum(axis=1) > 0
    normal[flip] *= -1
    indices = np.flatnonzero(interior)[consistent][observed]
    normals[indices] = normal
    mask = np.zeros((len(row), 1), dtype=np.float32)
    mask[indices] = 1
    return normals, mask


def _edges(points: np.ndarray, neighbors: int) -> tuple[np.ndarray, np.ndarray]:
    count = len(points)
    k = min(count - 1, neighbors)
    if k < 1:
        return np.empty((2, 0), dtype=np.int64), np.empty((0, EDGE_DIM), dtype=np.float32)
    delta = points[None, :, :] - points[:, None, :]
    distance_sq = np.square(delta).sum(axis=2)
    np.fill_diagonal(distance_sq, np.inf)
    senders = np.argsort(distance_sq, axis=1, kind="stable")[:, :k].reshape(-1)
    receivers = np.repeat(np.arange(count), k)
    distance = np.sqrt(distance_sq[receivers, senders])
    return np.stack((senders, receivers)), np.column_stack((delta[receivers, senders], distance))


class GraphBuilder:
    def __init__(self, config: GeometryConfig):
        self.config = config

    def __call__(self, frame: RGBDFrame) -> GeometricGraph:
        cfg = self.config
        depth = np.asarray(frame.depth_m, dtype=np.float32)
        intrinsic = np.asarray(frame.intrinsic_cv, dtype=np.float32)
        extrinsic = np.asarray(frame.world_to_camera_cv, dtype=np.float32)
        if depth.ndim != 2 or depth.size == 0 or frame.rgb.shape != (*depth.shape, 3):
            raise ValueError("Expected aligned RGB [H,W,3] and depth [H,W]")
        if intrinsic.shape != (3, 3) or extrinsic.shape not in {(3, 4), (4, 4)}:
            raise ValueError("Expected intrinsics [3,3] and world-to-camera extrinsics [3,4] or [4,4]")
        rotation, translation = extrinsic[:3, :3], extrinsic[:3, 3]
        if (
            not np.isfinite(intrinsic).all()
            or not np.isfinite(extrinsic).all()
            or intrinsic[0, 0] <= 0
            or intrinsic[1, 1] <= 0
            or not np.allclose(intrinsic[2], [0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4)
            or (len(extrinsic) == 4 and not np.allclose(extrinsic[3], [0, 0, 0, 1]))
        ):
            raise ValueError("Camera calibration must contain valid intrinsics and a rigid transform")

        valid = np.isfinite(depth) & (depth >= cfg.min_depth_m) & (depth <= cfg.max_depth_m)
        camera_xyz = backproject(np.where(valid, depth, 0), intrinsic)
        row, col = np.nonzero(valid)
        # x_camera = R x_world + t, using row vectors here.
        points = (camera_xyz[row, col] - translation) @ rotation
        inside = ((points >= cfg.workspace_min) & (points <= cfg.workspace_max)).all(axis=1)
        points, row, col = points[inside], row[inside], col[inside]
        sampled = _sample(points, cfg)
        points, row, col = points[sampled], row[sampled], col[sampled]
        normal, observed = _normals(camera_xyz, depth, valid, row, col, cfg.normal_jump_m)
        nodes = np.concatenate((points, normal @ rotation, observed), axis=1)
        edge_index, edges = _edges(points, cfg.neighbors)
        return GeometricGraph(nodes, edge_index, edges)
