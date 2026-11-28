"""Evaluate one policy checkpoint in closed-loop fixed-hole PegInsertionSide."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from scripts.run_utils import Experiment
from src.datasets.normalization import Normalization
from src.envs.config import observation_contract
from src.perception.geometry import GRAPH_SCHEMA_VERSION, GraphBuilder
from src.policies.graph_recurrent import GraphRecurrentPolicy
from src.policies.streaming import StreamingPolicy
from src.training.trainer import load_checkpoint
from src.utils.files import sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument(
        "--untrained",
        action="store_true",
        help="Create a fresh policy for a wiring smoke test",
    )
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    from src.envs.maniskill.adapter import PandaBenchmark
    from src.evaluation.evaluator import EvaluationConfig, Evaluator

    cfg = Experiment(args.config)
    env = cfg.env if args.horizon is None else replace(cfg.env, horizon=args.horizon)
    settings = EvaluationConfig(**cfg.section("evaluation"))
    if args.episodes is not None:
        settings = replace(settings, episodes=args.episodes)
    device = torch.device(settings.device)
    torch.set_num_threads(settings.cpu_threads)
    torch.manual_seed(0)
    model = GraphRecurrentPolicy(cfg.model).to(device)
    provenance = {
        "checkpoint": None,
        "untrained": args.untrained,
        "config_file": str(args.config.resolve()),
        "model": asdict(cfg.model),
        "geometry": asdict(cfg.geometry),
        "graph_schema": GRAPH_SCHEMA_VERSION,
        "env": asdict(env),
        "observation_contract": observation_contract(env),
        "evaluation": asdict(settings),
    }
    if args.checkpoint is None:
        stats = Normalization.identity(cfg.model.robot_dim)
    else:
        payload = load_checkpoint(args.checkpoint, device)
        compatibility = payload["compatibility"]
        if (
            compatibility["model"] != asdict(cfg.model)
            or compatibility["geometry"] != asdict(cfg.geometry)
            or compatibility["graph_schema"] != GRAPH_SCHEMA_VERSION
            or compatibility["observation_contract"] != observation_contract(env)
        ):
            raise ValueError(
                "Checkpoint model, geometry or observation contract differs from evaluation config"
            )
        prior_seeds = set().union(*payload["provenance"]["seeds"].values())
        if prior_seeds.intersection(
            range(settings.seed_start, settings.seed_start + settings.episodes)
        ):
            raise ValueError("Evaluation reset seeds overlap demonstration seeds")
        model.load_state_dict(payload["model_state"])
        stats = Normalization.from_dict(payload["normalization"])
        provenance.update(
            checkpoint=str(args.checkpoint.resolve()),
            checkpoint_sha256=sha256(args.checkpoint),
            epoch=payload["epoch"],
        )

    policy = StreamingPolicy(model, GraphBuilder(cfg.geometry), stats)
    evaluator = Evaluator(
        PandaBenchmark(env),
        policy,
        settings,
        args.output or cfg.paths.evaluation,
        provenance,
    )
    print(json.dumps(evaluator.run()["metrics"], indent=2))


if __name__ == "__main__":
    main()
