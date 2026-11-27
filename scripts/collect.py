"""Collect and record successful fixed-hole scripted demonstrations."""
import argparse
from pathlib import Path

import torch

from scripts.run_utils import Experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--train-episodes", type=int)
    parser.add_argument("--validation-episodes", type=int)
    parser.add_argument("--max-attempts", type=int)
    args = parser.parse_args()

    from src.datasets.collection import CollectionConfig, collect
    from src.envs.maniskill.adapter import PandaBenchmark

    cfg = Experiment(args.config)
    overrides = {
        name: getattr(args, name) for name in ("train_episodes", "validation_episodes", "max_attempts")
        if getattr(args, name) is not None
    }
    settings = CollectionConfig(**{**cfg.section("collection"), **overrides})
    torch.set_num_threads(1)
    collect(PandaBenchmark(cfg.env), args.output or cfg.paths.dataset, settings)


if __name__ == "__main__":
    main()
