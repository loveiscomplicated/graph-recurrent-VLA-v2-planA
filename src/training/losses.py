"""Behavioral cloning objective for normalized Panda delta pose and gripper."""
from torch import Tensor
from torch.nn import functional as F


def behavior_cloning_loss(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Average motion MSE and gripper BCE on the actual episode timesteps."""
    prediction, target = prediction[mask], target[mask]
    motion = F.mse_loss(prediction[:, :6], target[:, :6])
    gripper = F.binary_cross_entropy_with_logits(prediction[:, 6], target[:, 6])
    return motion + gripper
