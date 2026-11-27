"""Train a graph-recurrent policy on recorded Panda demonstrations."""
import argparse
from dataclasses import asdict
from pathlib import Path

from scripts.run_utils import Experiment
from src.datasets.episodes import EpisodeDataset
from src.envs.config import observation_contract
from src.perception.geometry import GraphBuilder
from src.training.trainer import TrainConfig, Trainer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = Experiment(args.config)
    settings = TrainConfig(**cfg.section("training"))
    dataset = EpisodeDataset(
        cfg.paths.dataset, cfg.paths.cache, GraphBuilder(cfg.geometry),
        contract=observation_contract(cfg.env), robot_dim=cfg.model.robot_dim, action_dim=cfg.model.action_dim,
    )
    effective = {
        "config_file": str(args.config.resolve()), "env": asdict(cfg.env),
        "geometry": asdict(cfg.geometry), "model": asdict(cfg.model), "training": asdict(settings),
        "paths": {key: str(path.resolve()) for key, path in vars(cfg.paths).items()},
        "resume": str(args.resume.resolve()) if args.resume else None,
    }
    Trainer(dataset, cfg.model, settings, cfg.paths.training, effective).run(args.resume)


if __name__ == "__main__":
    main()
