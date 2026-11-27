"""Observation and action contracts for the fixed-hole Panda benchmark."""
import numpy as np
import torch

from src.envs.config import ACTION_DIM, CONTROL_MODE, EnvConfig
from src.perception.rgbd import Observation, RGBDFrame

from .peg_insertion import make_peg_insertion_env

def _numpy(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def _single(value):
    array = _numpy(value)
    if array.ndim == 0 or array.shape[0] != 1:
        raise ValueError("Expected a single batched ManiSkill environment")
    return array[0]


class PandaBenchmark:
    def __init__(self, config: EnvConfig):
        self.config = config

    def make_env(self):
        return make_peg_insertion_env(
            obs_mode="rgb+depth",
            control_mode=CONTROL_MODE,
            device=self.config.device,
            render_backend=self.config.render_backend,
            sensor_configs=self.config.sensor_configs,
            max_episode_steps=self.config.horizon,
        )

    def observe(self, observation: dict) -> Observation:
        camera_name = self.config.camera
        images = observation["sensor_data"][camera_name]
        params = observation["sensor_param"][camera_name]
        rgb, depth_mm = _single(images["rgb"]), _single(images["depth"])
        if depth_mm.ndim != 3 or depth_mm.shape[-1] != 1 or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB and ManiSkill depth [1,H,W,1] in millimetres")
        camera = RGBDFrame(
            rgb.copy(),
            depth_mm[..., 0].astype(np.float32) * 0.001,
            _single(params["intrinsic_cv"]).astype(np.float32),
            _single(params["extrinsic_cv"]).astype(np.float32),
        )
        qpos = _single(observation["agent"]["qpos"])
        qvel = _single(observation["agent"]["qvel"])
        tcp_pose = _single(observation["extra"]["tcp_pose"]).copy()
        if qpos.shape != (9,) or qvel.shape != (9,) or tcp_pose.shape != (7,):
            raise ValueError("Expected Panda qpos[9], qvel[9] and world TCP pose[7]")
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

    @staticmethod
    def action(env, action: np.ndarray) -> torch.Tensor:
        if action.shape != (ACTION_DIM,) or env.action_space.shape != (ACTION_DIM,):
            raise ValueError("Expected Panda translation[3], rotation[3], gripper[1]")
        if not np.isfinite(action).all():
            raise ValueError("Panda action contains non-finite values")
        return torch.as_tensor(action, dtype=torch.float32, device=env.unwrapped.device)[None]


def scalar(value):
    """Read a flag or reward from a single-environment transition."""
    return _numpy(value).item()
