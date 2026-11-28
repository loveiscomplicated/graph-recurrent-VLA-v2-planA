"""Encode the measured Panda and calibrated ManiSkill camera observation."""

import numpy as np

from src.perception.rgbd import Observation, RGBDFrame


def panda_observation(rgb, depth_mm, intrinsic, extrinsic, qpos, qvel, tcp_pose):
    if depth_mm.ndim != 3 or depth_mm.shape[-1] != 1 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB and single-channel depth in millimetres")
    camera = RGBDFrame(
        rgb.copy(),
        depth_mm[..., 0].astype(np.float32) * 0.001,
        intrinsic.astype(np.float32),
        extrinsic.astype(np.float32),
    )
    if qpos.shape != (9,) or qvel.shape != (9,) or tcp_pose.shape != (7,):
        raise ValueError("Expected Panda qpos[9], qvel[9] and world TCP pose[7]")
    tcp_pose = tcp_pose.copy()
    quaternion = tcp_pose[3:]
    # A quaternion and its negation describe the same pose.
    nonzero = np.flatnonzero(quaternion)
    if not len(nonzero):
        raise ValueError("TCP observation has a zero quaternion")
    if quaternion[nonzero[0]] < 0:
        quaternion *= -1
    robot = np.concatenate((qpos, qvel, tcp_pose)).astype(np.float32)
    if not np.isfinite(robot).all():
        raise ValueError("Robot observation contains non-finite values")
    return Observation(camera, robot)
