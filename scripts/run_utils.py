"""Load experiment configuration and build simulator-independent settings."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.envs.config import ACTION_DIM, ROBOT_DIM, EnvConfig
from src.perception.geometry import GeometryConfig
from src.policies.graph_recurrent import ModelConfig


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Read a YAML or JSON configuration without changing scalar types."""
    config_path = Path(config_path)
    with config_path.open(encoding="utf-8") as file:
        if config_path.suffix.lower() == ".json":
            config = json.load(file)
        else:
            config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("Expected a YAML or JSON configuration mapping")
    return config


@dataclass(frozen=True)
class Paths:
    dataset: Path = Path("data/peg_insertion")
    cache: Path = Path("data/geometry_cache")
    training: Path = Path("checkpoints/peg_insertion")
    evaluation: Path = Path("outputs/evaluation.json")

    def __post_init__(self):
        for name, value in vars(self).items():
            object.__setattr__(self, name, Path(value))


class Experiment:
    def __init__(self, path: Path):
        self.raw = load_config(path)
        names = {
            "env",
            "geometry",
            "model",
            "collection",
            "training",
            "evaluation",
            "paths",
        }
        if self.raw.keys() - names:
            raise ValueError(
                f"Unknown configuration sections: {self.raw.keys() - names}"
            )
        for name, section in self.raw.items():
            if not isinstance(section, dict):
                raise ValueError(f"Configuration section {name} must be a mapping")
        self.env = EnvConfig(**self.section("env"))
        self.geometry = GeometryConfig(**self.section("geometry"))
        self.model = ModelConfig(**self.section("model"))
        self.paths = Paths(**self.section("paths"))
        if (self.model.robot_dim, self.model.action_dim) != (ROBOT_DIM, ACTION_DIM):
            raise ValueError(
                f"Panda config requires robot_dim={ROBOT_DIM}, action_dim={ACTION_DIM}"
            )

    def section(self, name: str) -> dict:
        return self.raw.get(name, {})
