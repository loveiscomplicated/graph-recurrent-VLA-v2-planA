"""Train-split statistics for robot observations and normalized action targets."""

from dataclasses import dataclass

import numpy as np

from src.envs.panda_actions import bound_action

from .episodes import EpisodeDataset


@dataclass(frozen=True)
class Normalization:
    robot_mean: np.ndarray
    robot_scale: np.ndarray
    motion_mean: np.ndarray
    motion_scale: np.ndarray

    @classmethod
    def fit(cls, dataset: EpisodeDataset):
        observations, actions = zip(
            *(dataset.labels(index) for index in dataset.splits["train"])
        )
        robot = np.concatenate(observations)
        motion = np.concatenate(actions)[:, :6]
        return cls(
            robot.mean(axis=0),
            np.maximum(robot.std(axis=0), 0.01),
            motion.mean(axis=0),
            np.maximum(motion.std(axis=0), 0.01),
        )

    @classmethod
    def identity(cls, robot_dim: int):
        return cls(
            np.zeros(robot_dim, np.float32),
            np.ones(robot_dim, np.float32),
            np.zeros(6, np.float32),
            np.ones(6, np.float32),
        )

    def to_dict(self) -> dict:
        return {key: value.tolist() for key, value in vars(self).items()}

    @classmethod
    def from_dict(cls, values: dict):
        return cls(
            **{
                key: np.asarray(value, dtype=np.float32)
                for key, value in values.items()
            }
        )

    def robot(self, values: np.ndarray) -> np.ndarray:
        return (values - self.robot_mean) / self.robot_scale

    def action_targets(self, actions: np.ndarray) -> np.ndarray:
        targets = np.empty_like(actions)
        targets[..., :6] = (actions[..., :6] - self.motion_mean) / self.motion_scale
        targets[..., 6] = actions[..., 6] > 0
        return targets

    def decode_action(self, prediction: np.ndarray) -> np.ndarray:
        action = np.empty_like(prediction)
        action[:6] = prediction[:6] * self.motion_scale + self.motion_mean
        action[6] = 1.0 if prediction[6] >= 0 else -1.0
        return bound_action(action)
