"""Edge-gated message passing and readout over a disjoint graph batch."""

from dataclasses import dataclass
from itertools import accumulate

import numpy as np
import torch
from torch import Tensor, nn

from src.perception.geometry import EDGE_DIM, NODE_DIM, GeometricGraph


@dataclass(frozen=True)
class PackedGraphs:
    nodes: Tensor
    edge_index: Tensor
    edges: Tensor
    owners: Tensor
    counts: Tensor

    @classmethod
    def from_graphs(cls, graphs: list[GeometricGraph], device: torch.device):
        if not graphs:
            raise ValueError("Pack at least one graph")
        counts = [len(graph.nodes) for graph in graphs]
        offsets = accumulate([0, *counts[:-1]])
        indices = [graph.edge_index + offset for graph, offset in zip(graphs, offsets)]
        return cls(
            torch.as_tensor(
                np.concatenate([graph.nodes for graph in graphs]), device=device
            ),
            torch.as_tensor(np.concatenate(indices, axis=1), device=device),
            torch.as_tensor(
                np.concatenate([graph.edges for graph in graphs]), device=device
            ),
            torch.as_tensor(np.repeat(np.arange(len(graphs)), counts), device=device),
            torch.as_tensor(counts, device=device),
        )


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, out_dim)
    )


class EdgeGatedLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        edge_input = 2 * hidden + EDGE_DIM
        self.message = _mlp(edge_input, hidden, hidden)
        self.gate = _mlp(edge_input, hidden, hidden)
        self.update = _mlp(2 * hidden, hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, features: Tensor, edge_index: Tensor, edges: Tensor) -> Tensor:
        sender, receiver = edge_index
        edge_input = torch.cat((features[sender], features[receiver], edges), dim=1)
        messages = self.message(edge_input) * torch.sigmoid(self.gate(edge_input))
        total = torch.zeros_like(features).index_add(0, receiver, messages)
        degree = torch.bincount(receiver, minlength=len(features)).unsqueeze(1)
        updated = self.update(torch.cat((features, total / degree.clamp_min(1)), dim=1))
        return torch.where(degree > 0, self.norm(features + updated), features)


class GraphEncoder(nn.Module):
    def __init__(self, hidden: int, layers: int, readout_dim: int):
        super().__init__()
        self.node_projection = nn.Linear(NODE_DIM, hidden)
        self.layers = nn.ModuleList(EdgeGatedLayer(hidden) for _ in range(layers))
        self.readout = nn.Sequential(
            nn.Linear(2 * hidden, readout_dim), nn.LayerNorm(readout_dim)
        )

    def forward(self, graphs: PackedGraphs) -> Tensor:
        features = self.node_projection(graphs.nodes)
        for layer in self.layers:
            features = layer(features, graphs.edge_index, graphs.edges)
        shape = (len(graphs.counts), features.shape[1])
        total = features.new_zeros(shape).index_add(0, graphs.owners, features)
        mean = total / graphs.counts[:, None].clamp_min(1)
        top = features.new_full(shape, -torch.inf).scatter_reduce(
            0, graphs.owners[:, None].expand_as(features), features, reduce="amax"
        )
        observed = graphs.counts[:, None] > 0
        top = torch.where(observed, top, 0.0)
        return torch.where(observed, self.readout(torch.cat((mean, top), dim=1)), 0.0)
