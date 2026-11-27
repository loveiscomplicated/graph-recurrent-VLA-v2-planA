"""An episode-local streaming session for a trained policy."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from src.datasets.normalization import Normalization
from src.models.graph.encoder import PackedGraphs
from src.perception.geometry import GraphBuilder
from src.perception.rgbd import Observation
from src.policies.graph_recurrent import GraphRecurrentPolicy


@dataclass(frozen=True)
class PolicyStep:
    action: np.ndarray
    nodes: int
    edges: int
    graph_seconds: float
    model_seconds: float


class StreamingPolicy:
    def __init__(self, model: GraphRecurrentPolicy, graph_builder: GraphBuilder, stats: Normalization):
        self.model = model.eval()
        self.graph_builder = graph_builder
        self.stats = stats
        self.device = next(model.parameters()).device
        self.frame = torch.zeros(1, dtype=torch.long, device=self.device)
        self.reset()

    def reset(self):
        self.state = None

    @torch.inference_mode()
    def act(self, observation: Observation) -> PolicyStep:
        start = perf_counter()
        graph = self.graph_builder(observation.camera)
        graph_end = perf_counter()
        packed = PackedGraphs.from_graphs([graph], self.device)
        robot = torch.as_tensor(self.stats.robot(observation.robot), device=self.device)[None, None]
        prediction, self.state = self.model(packed, robot, self.frame, self.state)
        action = self.stats.decode_action(prediction[0, 0].cpu().numpy())
        return PolicyStep(action, len(graph.nodes), len(graph.edges), graph_end - start, perf_counter() - graph_end)
