"""Convert the archived visible-peg demonstrations into aligned Plan A episodes."""

import argparse
import fcntl
import io
import json
import random
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np

from scripts.run_utils import Experiment
from src.datasets.episodes import ALIGNMENT, DATASET_VERSION, save_episode
from src.envs.config import CONTROL_MODE, EnvConfig, observation_contract
from src.envs.panda_actions import bound_action
from src.envs.panda_observation import panda_observation
from src.perception.rgbd import validate_camera_profile
from src.utils.files import sha256, write_json


def make_plan(source: Path, env: EnvConfig, counts: dict[str, int], seed: int):
    metadata, = source.rglob("dataset_metadata.tar.gz")
    with tarfile.open(metadata, "r:gz") as archive:
        manifest = json.load(archive.extractfile("dataset_manifest.json"))
    resolution = manifest["config"]["resolution"]
    camera = env.sensor_configs.get(env.camera, {})
    if (
        manifest["status"] != "COMPLETE"
        or manifest["config"]["control_mode"] != CONTROL_MODE
        or (camera.get("width"), camera.get("height")) != (resolution, resolution)
    ):
        raise ValueError("Expected a complete Panda delta-pose archive and a matching camera resolution")
    episodes = sorted(manifest["episodes"], key=lambda item: item["seed"])
    if (
        len(episodes) != sum(counts.values())
        or len({row["seed"] for row in episodes}) != len(episodes)
        or len({row["path"] for row in episodes}) != len(episodes)
        or any(row["steps"] < 1 or row["observations"] != row["steps"] + 1
               or not row["success"] for row in episodes)
    ):
        raise ValueError("Source must contain the requested number of successful, seed-disjoint episodes")
    random.Random(seed).shuffle(episodes)
    splits = (split for split, count in counts.items() for _ in range(count))
    records = [
        dict(row, split=split) for row, split in zip(episodes, splits, strict=True)
    ]
    return {
        "version": DATASET_VERSION,
        "alignment": ALIGNMENT,
        "contract": observation_contract(env),
        "source": {
            "run_id": manifest["run_id"],
            "metadata_sha256": sha256(metadata),
            "source_alignment": "observation_t_action_t_minus_1",
            "archives": manifest["archives"],
        },
        "split_seed": seed,
        "split_counts": counts,
        "episodes": records,
    }


def _observe(frame, camera):
    data = f"observation/sensor_data/{camera}/"
    calibration = f"observation/sensor_param/{camera}/"
    return panda_observation(
        frame[data + "rgb"][0], frame[data + "depth"][0],
        frame[calibration + "intrinsic_cv"][0], frame[calibration + "extrinsic_cv"][0],
        frame["observation/agent/qpos"][0], frame["observation/agent/qvel"][0],
        frame["observation/extra/tcp_pose"][0],
    )


def convert_shard(shard: Path, records: list[dict], output: Path, camera: str, profile: str | None = None):
    targets = {row["path"]: output / f"episode_{row['seed']:08d}.npz" for row in records}
    pending = {row["path"]: row["steps"] for row in records if not targets[row["path"]].is_file()}
    if pending:
        parts = defaultdict(lambda: ([], []))
        with tarfile.open(shard, "r|") as archive:
            for member in archive:
                group, _, name = member.name.rpartition("/")
                if group not in pending or not name.startswith("frame_") or not name.endswith(".npz"):
                    continue
                steps = pending[group]
                index = int(name[6:-4])
                samples, actions = parts[group]
                if not member.isfile() or index != len(samples):
                    raise ValueError(f"Invalid timestep order in {member.name}")
                with np.load(io.BytesIO(archive.extractfile(member).read()), allow_pickle=False) as frame:
                    # Frame t+1 stores the action applied to observation t.
                    if index:
                        actions.append(bound_action(frame["action"]))
                    if index < steps:
                        observation = _observe(frame, camera)
                        validate_camera_profile(observation.camera, profile)
                        samples.append(observation)
                if index == steps:
                    save_episode(targets[group], samples, actions)
                    del parts[group]
                    del pending[group]
                    if not pending:
                        break
    if pending:
        raise ValueError(f"Incomplete trajectories in {shard.name}: {', '.join(pending)}")
    result = []
    for row in records:
        path = targets[row["path"]]
        result.append({
            "seed": row["seed"], "steps": row["steps"], "split": row["split"],
            "source_path": row["path"], "path": path.name, "sha256": sha256(path),
        })
    return result


def run_import(source: Path, cfg: Experiment, counts: dict[str, int], seed: int, workers: int):
    plan = make_plan(source, cfg.env, counts, seed)
    print(f"Source {plan['source']['run_id']}; split {counts}; seed {seed}", flush=True)
    by_shard = defaultdict(list)
    for row in plan["episodes"]:
        by_shard[row["path"].split("/", 1)[0]].append(row)
    candidates = list(source.rglob("shard_*.tar"))
    archives = {path.name: path for path in candidates}
    if len(candidates) != len(archives) or set(by_shard) != {
        entry["shard"] for entry in plan["source"]["archives"]
    }:
        raise ValueError("Dataset shard layout differs from source manifest")
    for entry in plan["source"]["archives"]:
        path = archives.get(entry["file"])
        if path is None or path.stat().st_size != entry["size"]:
            raise ValueError(f"Missing or incomplete source archive {entry['file']}")
    names = sorted(by_shard)
    output = cfg.paths.dataset
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".import.lock"
    plan_path = output / "import_plan.json"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if plan_path.exists():
            if json.loads(plan_path.read_text()) != plan:
                raise ValueError(f"Existing import plan differs: {plan_path}")
        else:
            if any(path != lock_path for path in output.iterdir()):
                raise FileExistsError(f"Choose an empty dataset directory: {output}")
            write_json(plan_path, plan)
        converted = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = pool.map(
                convert_shard,
                (archives[name + ".tar"] for name in names),
                (by_shard[name] for name in names),
                repeat(output),
                repeat(cfg.env.camera),
                repeat(cfg.env.camera_profile),
            )
            for completed, rows in enumerate(results, 1):
                converted.extend(rows)
                print(f"Imported {completed}/{len(names)} shards ({len(converted)} episodes)", flush=True)
        if Counter(row["split"] for row in converted) != counts:
            raise ValueError("Imported split counts differ from plan")
        write_json(output / "manifest.json", dict(plan, episodes=converted))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--train", type=int, default=720)
    parser.add_argument("--validation", type=int, default=90)
    parser.add_argument("--test", type=int, default=90)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if min(args.train, args.validation, args.test, args.workers) < 1:
        parser.error("Split sizes and worker count must be positive")
    run_import(
        args.source, Experiment(args.config),
        {"train": args.train, "validation": args.validation, "test": args.test},
        args.split_seed, args.workers,
    )


if __name__ == "__main__":
    main()
