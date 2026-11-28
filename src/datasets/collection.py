"""Collect fixed-hole scripted demonstrations with explicit episode splits."""

from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

from src.envs.config import observation_contract
from src.envs.maniskill.adapter import PandaBenchmark, scalar
from src.envs.maniskill.scripted_expert import ScriptedExpert
from src.envs.panda_actions import bound_action
from src.utils.files import sha256, write_json

from .episodes import ALIGNMENT, DATASET_VERSION, save_episode


@dataclass(frozen=True)
class CollectionConfig:
    train_episodes: int = 16
    validation_episodes: int = 4
    seed_start: int = 0
    max_attempts: int = 100

    def __post_init__(self):
        for name in ("train_episodes", "validation_episodes", "max_attempts"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"collection.{name} must be a positive integer")
        if self.max_attempts < self.train_episodes + self.validation_episodes:
            raise ValueError(
                "collection.max_attempts must cover the requested episode count"
            )
        if type(self.seed_start) is not int or self.seed_start < 0:
            raise ValueError("collection.seed_start must be a nonnegative integer")


def collect(benchmark: PandaBenchmark, root: Path, config: CollectionConfig) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Choose an empty collection directory: {root}")
    manifest_path = root / "manifest.json"
    # Reserve the manifest before creating the simulator.
    with manifest_path.open("x"):
        pass
    manifest = {
        "version": DATASET_VERSION,
        "alignment": ALIGNMENT,
        "contract": observation_contract(benchmark.config),
        "environment_settings": asdict(benchmark.config),
        "expert": {
            "name": "ScriptedExpert",
            "legacy_commit": "42e2efc",
            "code_sha256": sha256(
                Path(__file__).parent.parent / "envs/maniskill/scripted_expert.py"
            ),
        },
        "versions": {
            name: version(name)
            for name in ("mani-skill", "sapien", "gymnasium", "torch", "numpy")
        },
        "collection": asdict(config),
        "complete": False,
        "episodes": [],
        "attempts": [],
    }
    write_json(manifest_path, manifest)
    env = benchmark.make_env()
    try:
        target = config.train_episodes + config.validation_episodes
        for seed in range(config.seed_start, config.seed_start + config.max_attempts):
            raw, _ = env.reset(seed=seed)
            expert = ScriptedExpert(env)
            samples, actions = [], []
            for _ in range(benchmark.config.horizon):
                samples.append(benchmark.observe(raw))
                clean = bound_action(expert.act())
                actions.append(clean)
                raw, _, terminated, truncated, info = env.step(
                    benchmark.action(env, clean)
                )
                success = bool(scalar(info["success"]))
                if success or scalar(terminated) or scalar(truncated):
                    break

            attempt = dict(seed=seed, steps=len(actions), success=success)
            manifest["attempts"].append(attempt)
            if success:
                split = (
                    "train"
                    if len(manifest["episodes"]) < config.train_episodes
                    else "validation"
                )
                path = root / f"episode_{seed:08d}.npz"
                save_episode(path, samples, actions)
                manifest["episodes"].append(
                    {
                        **attempt,
                        "split": split,
                        "path": path.name,
                        "sha256": sha256(path),
                    }
                )
            manifest["complete"] = len(manifest["episodes"]) == target
            write_json(manifest_path, manifest)
            print(
                f"seed={seed} steps={len(actions)} success={success} kept={len(manifest['episodes'])}/{target}",
                flush=True,
            )
            if manifest["complete"]:
                return manifest
    finally:
        env.close()
    raise RuntimeError(
        f"Collected {len(manifest['episodes'])}/{target} successful episodes in "
        f"{config.max_attempts} attempts. Partial manifest saved at {manifest_path}"
    )
