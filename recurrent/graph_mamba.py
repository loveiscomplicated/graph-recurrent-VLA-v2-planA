"""Generic scene graph encoding and joint Graph–Mamba policy."""

import numpy as np
import torch
from torch import nn

from graph.gated_mpnn import ConfidenceAttentionPool, EdgeGatedMPNNLayer, mlp
from graph.scene_geometry import SceneGraph
from recurrent.surface_mamba import MambaController, decode_action, detach_recurrent_state


ROBOT_DIM = 15


class SceneEncoder(nn.Module):
    """One shared branch of the legacy Edge-Gated MPNN for the whole scene."""

    def __init__(self):
        super().__init__()
        self.hidden = 128
        self.node_encoder = mlp(3, self.hidden, self.hidden)
        self.layers = nn.ModuleList(
            EdgeGatedMPNNLayer(self.hidden, 4) for _ in range(3)
        )
        self.pool = ConfidenceAttentionPool(self.hidden)

    def forward(self, graph: SceneGraph):
        reference = self.node_encoder[0].weight
        xyz = graph.xyz_world.to(reference)
        if len(xyz) == 0:
            return reference.new_zeros(self.hidden)
        edge_index = graph.edge_index.to(reference.device)
        edge_features = graph.edge_features.to(reference)
        confidence = xyz.new_ones(len(xyz))
        hidden = self.node_encoder(xyz)
        for layer in self.layers:
            hidden = layer(hidden, edge_index, edge_features, confidence)
        pooled, _ = self.pool(hidden[None], confidence[None], confidence[None].bool())
        return pooled[0]


class GraphMambaPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.gnn = SceneEncoder()
        self.mamba = MambaController(observation_dim=self.gnn.hidden + ROBOT_DIM)

    def forward(self, graphs, robot: torch.Tensor, state=None):
        """Forward independent right-padded episodes or stream one step."""
        if (
            robot.ndim != 3 or robot.shape[2] != ROBOT_DIM or len(graphs) != robot.shape[0]
            or not len(graphs) or any(not 0 < len(row) <= robot.shape[1] for row in graphs)
        ):
            raise ValueError("Expected graph episodes and padded Robot15 [B,T,15]")
        latents = nn.utils.rnn.pad_sequence(
            [torch.stack([self.gnn(graph) for graph in row]) for row in graphs],
            batch_first=True,
        )
        if robot.shape[1] != latents.shape[1]:
            raise ValueError("Robot padding must match the longest graph episode")
        return self.mamba(torch.cat((latents, robot), dim=-1), state)


class OnlineGraphMamba:
    """Keep the Surface-Mamba streaming state within one episode."""

    def __init__(self, model: GraphMambaPolicy, statistics):
        self.model = model.eval()
        self.statistics = statistics
        self.reset()

    def reset(self):
        self.state = None

    @torch.inference_mode()
    def act(self, graph: SceneGraph, robot: np.ndarray) -> np.ndarray:
        stats = self.statistics
        normalized = (robot - stats["obs_mean"]) / stats["obs_std"] * stats["obs_keep"]
        tensor = torch.as_tensor(normalized).to(next(self.model.parameters()))
        prediction, self.state = self.model([[graph]], tensor.reshape(1, 1, ROBOT_DIM), self.state)
        self.state = detach_recurrent_state(self.state)
        return decode_action(prediction[0, 0].cpu().float().numpy(), stats)
