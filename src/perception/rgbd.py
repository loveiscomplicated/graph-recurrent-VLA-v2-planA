"""Calibrated RGB-D and measured robot observations."""
from dataclasses import dataclass

import numpy as np

from src.envs.config import (
    SHARED_CAMERA_EYE,
    SHARED_CAMERA_PROFILE,
    SHARED_CAMERA_TARGET,
    SHARED_CAMERA_VERTICAL_FOV,
)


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


def validate_camera_profile(frame: RGBDFrame, profile: str | None) -> None:
    """Check that recorded calibration matches the declared fixed camera."""
    if profile is None:
        return
    if profile != SHARED_CAMERA_PROFILE:
        raise ValueError(f"Unknown camera profile: {profile}")
    extrinsic = np.asarray(frame.world_to_camera_cv)
    intrinsic = np.asarray(frame.intrinsic_cv)
    if extrinsic.shape not in {(3, 4), (4, 4)} or intrinsic.shape != (3, 3):
        raise ValueError("Invalid calibration for shared base camera")
    rotation, translation = extrinsic[:3, :3], extrinsic[:3, 3]
    eye = np.asarray(SHARED_CAMERA_EYE)
    direction = np.asarray(SHARED_CAMERA_TARGET) - eye
    direction /= np.linalg.norm(direction)
    right = np.cross(direction, [0, 0, 1])
    right /= np.linalg.norm(right)
    focal_length = frame.depth_m.shape[0] / (
        2 * np.tan(np.deg2rad(SHARED_CAMERA_VERTICAL_FOV) / 2)
    )
    if (
        not np.isfinite(extrinsic).all()
        or not np.isfinite(intrinsic).all()
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
        or not np.allclose(-rotation.T @ translation, eye, atol=1e-4)
        or not np.allclose(rotation[2], direction, atol=1e-4)
        or not np.allclose(rotation[0], right, atol=1e-4)
        or not np.allclose([intrinsic[0, 0], intrinsic[1, 1]], focal_length, rtol=1e-4, atol=1e-4)
    ):
        raise ValueError("Recorded camera calibration does not match shared_peg_v1")


def backproject(depth_m: np.ndarray, intrinsic: np.ndarray) -> np.ndarray:
    """Map depth at pixel centres to OpenCV camera XYZ in metres."""
    row, col = np.indices(depth_m.shape, dtype=np.float32)
    pixels = np.stack((col, row, np.ones_like(col)), axis=-1)
    return (pixels @ np.linalg.inv(intrinsic).T) * depth_m[..., None]
