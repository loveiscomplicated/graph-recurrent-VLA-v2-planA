"""Calibrated RGB-D and measured robot observations."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RGBDFrame:
    rgb: np.ndarray
    depth_m: np.ndarray
    intrinsic_cv: np.ndarray
    world_to_camera_cv: np.ndarray


@dataclass(frozen=True)
class Observation:
    camera: RGBDFrame
    robot: np.ndarray


def backproject(depth_m: np.ndarray, intrinsic: np.ndarray) -> np.ndarray:
    """Map depth at pixel centres to OpenCV camera XYZ in metres."""
    row, col = np.indices(depth_m.shape, dtype=np.float32)
    pixels = np.stack((col, row, np.ones_like(col)), axis=-1)
    return (pixels @ np.linalg.inv(intrinsic).T) * depth_m[..., None]
