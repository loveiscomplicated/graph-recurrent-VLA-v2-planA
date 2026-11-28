"""Observation and action contracts for the fixed-hole Panda benchmark."""
import numpy as np
import torch

from src.envs.config import ACTION_DIM, CONTROL_MODE, EnvConfig
from src.envs.panda_observation import panda_observation
from src.perception.rgbd import Observation, validate_camera_profile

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
        result = panda_observation(
            _single(images["rgb"]),
            _single(images["depth"]),
            _single(params["intrinsic_cv"]),
            _single(params["extrinsic_cv"]),
            _single(observation["agent"]["qpos"]),
            _single(observation["agent"]["qvel"]),
            _single(observation["extra"]["tcp_pose"]),
        )
        validate_camera_profile(result.camera, self.config.camera_profile)
        return result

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
