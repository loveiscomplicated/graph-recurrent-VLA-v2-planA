"""Evaluate one checkpoint in a fixed-hole ManiSkill environment."""
from dataclasses import dataclass
from pathlib import Path

import torch

from src.envs.maniskill.adapter import PandaBenchmark
from src.policies.streaming import StreamingPolicy
from src.utils.files import write_json

from .metrics import summarize
from .rollout import rollout


@dataclass(frozen=True)
class EvaluationConfig:
    episodes: int = 10
    seed_start: int = 10000
    device: str = "cpu"
    cpu_threads: int = 1

    def __post_init__(self):
        for name in ("episodes", "cpu_threads"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"evaluation.{name} must be a positive integer")
        if type(self.seed_start) is not int or self.seed_start < 0:
            raise ValueError("evaluation.seed_start must be a nonnegative integer")
        torch.device(self.device)


class Evaluator:
    def __init__(
        self, benchmark: PandaBenchmark, policy: StreamingPolicy, settings: EvaluationConfig,
        output: Path, provenance: dict,
    ):
        self.benchmark = benchmark
        self.policy = policy
        self.settings = settings
        self.output = output
        self.provenance = provenance

    def run(self) -> dict:
        if self.output.exists():
            raise FileExistsError(f"Choose a new evaluation output: {self.output}")
        env = self.benchmark.make_env()
        try:
            episodes = [
                rollout(env, self.benchmark, self.policy, seed)
                for seed in range(self.settings.seed_start, self.settings.seed_start + self.settings.episodes)
            ]
        finally:
            env.close()
        report = {"provenance": self.provenance, "metrics": summarize(episodes), "episodes": episodes}
        write_json(self.output, report)
        return report
