"""Joint behavior cloning using the Surface-Mamba episode objective."""

import torch

from recurrent.graph_mamba import GraphMambaPolicy
from recurrent.surface_mamba import behavior_cloning_loss, normalize_episode, pad_episodes
from training.surface_mamba_controller import _save_checkpoint, optimize_bc_loss


def bc_batch(model, episodes, statistics):
    device = next(model.parameters()).device
    robot, action, gripper, mask = pad_episodes([
        normalize_episode(episode.robot, episode.raw_actions, statistics)
        for episode in episodes
    ], device)
    prediction, _ = model([episode.graphs for episode in episodes], robot)
    return behavior_cloning_loss(prediction, action, gripper, mask)


def train_step(model, optimizer, episodes, statistics, *, gradient_clip_norm):
    model.train()
    loss = bc_batch(model, episodes, statistics)
    norm = optimize_bc_loss(model, optimizer, loss, gradient_clip_norm)
    return loss.detach(), norm.detach()


def save_checkpoint(path, model, optimizer, statistics, identity):
    if path.exists():
        raise FileExistsError(path)
    _save_checkpoint(path, {
        "format": "graph_mamba_v1",
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "statistics": {key: torch.as_tensor(value).cpu() for key, value in statistics.items()},
        "identity": identity,
    })


def load_checkpoint(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format"] != "graph_mamba_v1":
        raise ValueError(f"Unsupported Graph–Mamba checkpoint format: {path}")
    model = GraphMambaPolicy().to(device)
    model.load_state_dict(payload["model"], strict=True)
    stats = {key: value.numpy() for key, value in payload["statistics"].items()}
    return model, stats, payload["optimizer"], payload["identity"]
