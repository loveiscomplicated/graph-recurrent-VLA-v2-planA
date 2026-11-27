"""Joint graph encoder, feature projection, Mamba and action head."""
from dataclasses import dataclass, fields

import torch
from torch import Tensor, nn

from src.models.graph.encoder import GraphEncoder, PackedGraphs
from src.models.recurrent.mamba import MambaController, RecurrentState


@dataclass(frozen=True)
class ModelConfig:
    robot_dim: int = 25
    action_dim: int = 7
    graph_hidden: int = 112
    graph_layers: int = 3
    graph_readout: int = 256
    d_model: int = 192
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    mamba_layers: int = 2

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value < 1:
                raise ValueError(f"model.{field.name} must be a positive integer")


class GraphRecurrentPolicy(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.graph_encoder = GraphEncoder(config.graph_hidden, config.graph_layers, config.graph_readout)
        self.projection = nn.Linear(config.graph_readout + config.robot_dim, config.d_model)
        self.controller = MambaController(
            config.d_model, config.d_state, config.d_conv, config.expand, config.mamba_layers
        )
        self.action_head = nn.Sequential(
            nn.Linear(config.d_model, 128), nn.SiLU(), nn.Linear(128, config.action_dim)
        )

    def forward(
        self,
        graphs: PackedGraphs,
        robot: Tensor,
        frame_indices: Tensor,
        state: RecurrentState | None = None,
    ) -> tuple[Tensor, RecurrentState]:
        """Scatter real graph readouts into a right-padded [batch, time] grid.

        frame_indices gives the row-major [batch, time] index of each graph.
        Padded suffixes have no action loss and recurrent states are episode-local.
        """
        readout = self.graph_encoder(graphs)
        batch, length, _ = robot.shape
        flattened = readout.new_zeros((batch * length, readout.shape[-1]))
        latent = flattened.index_copy(0, frame_indices, readout).view(batch, length, -1)
        inputs = self.projection(torch.cat((latent, robot), dim=-1))
        hidden, state = self.controller(inputs, state)
        return self.action_head(hidden), state
