"""Versioned raw demonstrations and reusable geometry-only episode cache."""

import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from hashlib import sha256 as hash_bytes
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np

from src.perception.geometry import GRAPH_SCHEMA_VERSION, GeometricGraph, GraphBuilder
from src.perception.rgbd import Observation, RGBDFrame, validate_camera_profile
from src.utils.files import atomic_output, sha256

DATASET_VERSION = 1
ALIGNMENT = "observation_t_action_t_before_step"


@dataclass(frozen=True)
class Episode:
    robot: np.ndarray
    actions: np.ndarray
    graphs: list[GeometricGraph]


def save_episode(path: Path, samples: list[Observation], actions: list[np.ndarray]):
    """Store only the policy observation and the expert action at each timestep."""
    if not samples or len(samples) != len(actions):
        raise ValueError("An episode needs one action per pre-action observation")
    with atomic_output(path) as target:
        np.savez_compressed(
            target,
            rgb=np.stack([sample.camera.rgb for sample in samples]),
            depth_m=np.stack([sample.camera.depth_m for sample in samples]),
            intrinsic_cv=np.stack([sample.camera.intrinsic_cv for sample in samples]),
            extrinsic_cv=np.stack(
                [sample.camera.world_to_camera_cv for sample in samples]
            ),
            robot=np.stack([sample.robot for sample in samples]),
            actions=np.stack(actions),
        )


def _offsets(counts) -> np.ndarray:
    return np.cumsum([0, *counts], dtype=np.int64)


class EpisodeDataset:
    def __init__(
        self,
        root: Path,
        cache: Path,
        graph_builder: GraphBuilder,
        *,
        contract: dict,
        robot_dim: int,
        action_dim: int,
    ):
        self.root = root
        self.cache = cache
        self.contract = contract
        self.graph_builder = graph_builder
        self.robot_dim = robot_dim
        self.action_dim = action_dim
        manifest_path = root / "manifest.json"
        with manifest_path.open(encoding="utf-8") as source:
            manifest = json.load(source)
        if (
            manifest.get("version") != DATASET_VERSION
            or manifest.get("alignment") != ALIGNMENT
        ):
            raise ValueError("Unsupported episode schema or action alignment")
        if manifest.get("contract") != contract:
            raise ValueError(
                "Dataset observation/action contract differs from experiment config"
            )
        self.manifest_sha256 = sha256(manifest_path)
        self.records = manifest["episodes"]
        self.splits = {"train": [], "validation": [], "test": []}
        seen_seeds, seen_paths = set(), set()
        for index, row in enumerate(self.records):
            path = Path(row["path"])
            seed = row["seed"]
            if (
                path.name != row["path"]
                or path.suffix != ".npz"
                or row["split"] not in self.splits
                or type(seed) is not int
                or seed < 0
                or seed in seen_seeds
                or path in seen_paths
                or type(row["steps"]) is not int
                or row["steps"] < 1
            ):
                raise ValueError(f"Invalid or duplicate episode manifest entry: {row}")
            if sha256(root / path) != row["sha256"]:
                raise ValueError(f"Episode checksum mismatch: {path}")
            seen_seeds.add(seed)
            seen_paths.add(path)
            self.splits[row["split"]].append(index)
        if not self.splits["train"] or not self.splits["validation"]:
            raise ValueError(
                "Dataset needs nonempty, seed-disjoint train and validation splits"
            )
        cache_spec = {
            "version": GRAPH_SCHEMA_VERSION,
            "geometry": asdict(graph_builder.config),
        }
        self.cache_key = hash_bytes(
            json.dumps(cache_spec, sort_keys=True).encode()
        ).hexdigest()

    def _raw(self, index):
        return np.load(self.root / self.records[index]["path"], allow_pickle=False)

    def labels(self, index) -> tuple[np.ndarray, np.ndarray]:
        row = self.records[index]
        with self._raw(index) as raw:
            robot, actions = raw["robot"].astype(np.float32), raw["actions"].astype(
                np.float32
            )
        if robot.shape != (row["steps"], self.robot_dim) or actions.shape != (
            row["steps"],
            self.action_dim,
        ):
            raise ValueError(f"Invalid robot or action shape in {row['path']}")
        if not np.isfinite(robot).all() or not np.isfinite(actions).all():
            raise ValueError(f"Non-finite robot observation or action in {row['path']}")
        if np.any(np.abs(actions) > 1.00001) or np.any(
            np.linalg.norm(actions[:, 3:6], axis=1) > 1.00001
        ):
            raise ValueError(f"Invalid normalized Panda action bounds in {row['path']}")
        return robot, actions

    def _cache_path(self, index):
        return self.cache / self.cache_key / (self.records[index]["sha256"] + ".npz")

    def _build_cache(self, index, path):
        with self._raw(index) as raw:
            frames = [
                raw[key] for key in ("rgb", "depth_m", "intrinsic_cv", "extrinsic_cv")
            ]
            if any(len(array) != self.records[index]["steps"] for array in frames):
                raise ValueError(
                    f"Unaligned camera arrays in {self.records[index]['path']}"
                )
            start = perf_counter()
            graphs = []
            for values in zip(*frames, strict=True):
                frame = RGBDFrame(*values)
                validate_camera_profile(frame, self.contract.get("camera_profile"))
                graphs.append(self.graph_builder(frame))
            seconds = perf_counter() - start
        with atomic_output(path) as target:
            np.savez(
                target,
                nodes=np.concatenate([graph.nodes for graph in graphs]),
                edges=np.concatenate([graph.edges for graph in graphs]),
                edge_index=np.concatenate(
                    [graph.edge_index for graph in graphs], axis=1
                ),
                node_offsets=_offsets([len(graph.nodes) for graph in graphs]),
                edge_offsets=_offsets([len(graph.edges) for graph in graphs]),
                build_seconds=seconds,
            )

    def _prepare_episode(self, index):
        path = self._cache_path(index)
        cached = path.exists()
        if not cached:
            self._build_cache(index, path)
        with np.load(path, allow_pickle=False) as cache:
            nodes, edges = cache["node_offsets"], cache["edge_offsets"]
            return (
                len(nodes) - 1, int(nodes[-1]), int(edges[-1]),
                int((np.diff(nodes) == 0).sum()), float(cache["build_seconds"]), int(cached),
            )

    def prepare(self, indices=None, *, workers: int = 1) -> dict:
        if indices is None:
            indices = range(len(self.records))
        summary = dict(
            frames=0, nodes=0, edges=0, empty_graphs=0, build_seconds=0.0, cache_hits=0
        )
        # Spawn clean CPU workers even if the trainer has initialized CUDA.
        executor = (
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
            if workers > 1 else nullcontext()
        )
        with executor as pool:
            distribute = map if pool is None else pool.map
            for completed, row in enumerate(distribute(self._prepare_episode, indices), 1):
                for key, value in zip(summary, row, strict=True):
                    summary[key] += value
                if completed % 60 == 0:
                    print(f"geometry cache {completed}/{len(indices)} episodes", flush=True)
        return summary

    def __getitem__(self, index) -> Episode:
        robot, actions = self.labels(index)
        path = self._cache_path(index)
        if not path.exists():
            self._build_cache(index, path)
        with np.load(path, allow_pickle=False) as cache:
            nodes, edges, indices = cache["nodes"], cache["edges"], cache["edge_index"]
            node_offsets, edge_offsets = cache["node_offsets"], cache["edge_offsets"]
        graphs = []
        for step in range(len(actions)):
            node_slice = slice(node_offsets[step], node_offsets[step + 1])
            edge_slice = slice(edge_offsets[step], edge_offsets[step + 1])
            graphs.append(
                GeometricGraph(
                    nodes[node_slice], indices[:, edge_slice], edges[edge_slice]
                )
            )
        return Episode(robot, actions, graphs)
