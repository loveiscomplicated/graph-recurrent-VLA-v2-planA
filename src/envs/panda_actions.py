"""Normalized actions for Panda's pd_ee_delta_pose controller."""
import numpy as np

from .config import ACTION_DIM


def bound_action(action: np.ndarray) -> np.ndarray:
    """Match ManiSkill's translation/gripper bounds and rotation norm limit."""
    action = np.array(action, dtype=np.float32, copy=True)
    if action.shape != (ACTION_DIM,) or not np.isfinite(action).all():
        raise ValueError("Expected finite Panda translation[3], rotation[3], gripper[1]")
    action[:3] = np.clip(action[:3], -1, 1)
    action[6] = np.clip(action[6], -1, 1)
    rotation = action[3:6]
    norm = np.linalg.norm(rotation)
    if norm > 1:
        rotation /= norm
    return action
