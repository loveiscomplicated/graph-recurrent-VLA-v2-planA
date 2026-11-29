"""Depth-derived geometry for one unbatched Main RGB-D frame."""

from dataclasses import dataclass

import numpy as np
import torch

from graph.build_graph.graph_builder import geometric_edge_features, incoming_edges
from visual.peg_surface_points import camera_to_world, lift, spread_points


@dataclass(frozen=True)
class SceneGraph:
    xyz_world: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    valid_depth_pixels: int
    depth_pixels: int


def scene_graph(depth_mm, intrinsic_cv, extrinsic_cv, *, max_nodes: int, neighbors: int | None):
    """Use the legacy image FPS and CV backprojection on positive depth support.

    The caller supplies the point budget and edge rule (None means complete).
    Sparse frames retain their available nodes, including an empty graph.
    """
    if type(max_nodes) is not int or max_nodes < 1:
        raise ValueError("max_nodes must be a positive integer")
    if neighbors is not None and (type(neighbors) is not int or neighbors < 1):
        raise ValueError("neighbors must be None or a positive integer")

    depth = np.asarray(depth_mm)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 2 or depth.dtype != np.int16:
        raise ValueError("Expected signed millimetre depth [H,W] or [H,W,1]")
    intrinsic = np.asarray(intrinsic_cv)
    extrinsic = np.asarray(extrinsic_cv)
    if (
        intrinsic.shape != (3, 3) or extrinsic.shape != (3, 4)
        or not np.isfinite(intrinsic).all() or not np.isfinite(extrinsic).all()
    ):
        raise ValueError("Expected finite CV camera matrices K[3,3] and E[3,4]")

    valid = depth > 0
    pixels = np.argwhere(valid)[:, ::-1].astype(np.float32)
    count = min(len(pixels), max_nodes)
    selected = spread_points(pixels, count) if count < len(pixels) else pixels
    _, xyz_camera = lift(selected, depth, valid, intrinsic, np.ones(count, dtype=bool))
    xyz = torch.from_numpy(camera_to_world(xyz_camera, extrinsic))

    if count < 2:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    else:
        indices = torch.arange(count)
        distances = torch.cdist(xyz, xyz) if neighbors is not None else None
        edge_index = torch.cat([
            incoming_edges(distances, indices[indices != dst], dst, neighbors)
            for dst in range(count)
        ], dim=1)
    relative, distance = geometric_edge_features(xyz, edge_index)
    return SceneGraph(xyz, edge_index, torch.cat((relative, distance), dim=-1),
                      len(pixels), depth.size)
