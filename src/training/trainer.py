"""Joint graph encoder and recurrent behavioral cloning training."""

import platform
import random
from dataclasses import asdict, dataclass
from itertools import count
from pathlib import Path

import numpy as np
import torch

from src.datasets.episodes import Episode, EpisodeDataset
from src.datasets.normalization import Normalization
from src.models.graph.encoder import PackedGraphs
from src.perception.geometry import GRAPH_SCHEMA_VERSION
from src.policies.graph_recurrent import GraphRecurrentPolicy, ModelConfig
from src.utils.files import atomic_output, write_json

from .losses import behavior_cloning_loss

CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class TrainConfig:
    epochs: int | None = 10
    batch_size: int = 2
    sequence_chunk: int = 8
    learning_rate: float = 0.0003
    weight_decay: float = 0.0001
    grad_clip: float = 1.0
    seed: int = 0
    device: str = "cpu"
    cpu_threads: int = 1
    cache_workers: int = 1
    early_stopping_patience: int | None = None

    def __post_init__(self):
        if self.epochs is not None and (type(self.epochs) is not int or self.epochs < 1):
            raise ValueError("training.epochs must be a positive integer or null")
        for name in ("batch_size", "sequence_chunk", "cpu_threads", "cache_workers"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"training.{name} must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("training.seed must be a nonnegative integer")
        patience = self.early_stopping_patience
        if patience is not None and (type(patience) is not int or patience < 1):
            raise ValueError("training.early_stopping_patience must be a positive integer")
        rates = (self.learning_rate, self.weight_decay, self.grad_clip)
        if (
            not np.isfinite(rates).all()
            or self.learning_rate <= 0
            or self.weight_decay < 0
            or self.grad_clip <= 0
        ):
            raise ValueError(
                "Expected positive learning rate and grad clip, and nonnegative weight decay"
            )
        torch.device(self.device)


def load_checkpoint(path: Path, device: torch.device) -> dict:
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported policy checkpoint: {path}")
    return payload


def _batches(indices: list[int], size: int):
    for start in range(0, len(indices), size):
        yield indices[start : start + size]


def _chunk(episodes: list[Episode], start: int, length: int, device: torch.device):
    robot = np.zeros(
        (len(episodes), length, episodes[0].robot.shape[1]), dtype=np.float32
    )
    actions = np.zeros(
        (len(episodes), length, episodes[0].actions.shape[1]), dtype=np.float32
    )
    mask = np.zeros((len(episodes), length), dtype=bool)
    graphs = []
    for row, episode in enumerate(episodes):
        part = slice(start, start + length)
        count = len(episode.graphs[part])
        robot[row, :count] = episode.robot[part]
        actions[row, :count] = episode.actions[part]
        mask[row, :count] = True
        graphs.extend(episode.graphs[part])
    return (
        PackedGraphs.from_graphs(graphs, device),
        torch.from_numpy(robot).to(device),
        torch.from_numpy(actions).to(device),
        torch.from_numpy(mask).to(device),
        torch.from_numpy(np.flatnonzero(mask)).to(device),
    )


class Trainer:
    def __init__(
        self,
        dataset: EpisodeDataset,
        model: ModelConfig,
        settings: TrainConfig,
        output: Path,
        effective_config: dict,
    ):
        self.dataset = dataset
        self.model_config = model
        self.settings = settings
        self.output = output
        self.effective_config = effective_config
        self.device = torch.device(settings.device)

    def _epoch(self, model, indices, stats, optimizer=None):
        model.train(optimizer is not None)
        loss_sum, total_frames = 0.0, 0
        for group in _batches(indices, self.settings.batch_size):
            episodes = [self.dataset[index] for index in group]
            episodes = [
                Episode(
                    stats.robot(item.robot),
                    stats.action_targets(item.actions),
                    item.graphs,
                )
                for item in episodes
            ]
            frame_count = sum(len(item.actions) for item in episodes)
            max_length = max(len(item.actions) for item in episodes)
            state = None
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(optimizer is not None):
                for start in range(0, max_length, self.settings.sequence_chunk):
                    length = min(max_length - start, self.settings.sequence_chunk)
                    packed, robot, target, mask, frames = _chunk(
                        episodes, start, length, self.device
                    )
                    prediction, state = model(packed, robot, frames, state)
                    # Keep the causal values across chunks while bounding the backward graph.
                    state = tuple((conv.detach(), ssm.detach()) for conv, ssm in state)
                    loss = behavior_cloning_loss(prediction, target, mask)
                    valid_frames = len(frames)
                    loss_sum += loss.detach().item() * valid_frames
                    if optimizer is not None:
                        (loss * (valid_frames / frame_count)).backward()
            if optimizer is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), self.settings.grad_clip, error_if_nonfinite=True
                )
                optimizer.step()
            total_frames += frame_count
        return loss_sum / total_frames

    def run(self, resume: Path | None = None) -> list[dict]:
        args = self.settings
        torch.set_num_threads(args.cpu_threads)
        random.seed(args.seed)
        np.random.seed(args.seed % 2**32)
        torch.manual_seed(args.seed)
        self.output.mkdir(parents=True, exist_ok=True)
        checkpoint = self.output / "last.pt"
        if checkpoint.exists() and (
            resume is None or resume.resolve() != checkpoint.resolve()
        ):
            raise FileExistsError(
                f"{checkpoint} already exists. Resume it or choose a new output."
            )

        model = GraphRecurrentPolicy(self.model_config).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
        )
        compatibility = {
            "model": asdict(self.model_config),
            "geometry": asdict(self.dataset.graph_builder.config),
            "graph_schema": GRAPH_SCHEMA_VERSION,
            "observation_contract": self.dataset.contract,
            "dataset_manifest_sha256": self.dataset.manifest_sha256,
            "training": {
                key: value
                for key, value in asdict(args).items()
                if key not in {"epochs", "device", "cpu_threads", "cache_workers"}
                and value is not None
            },
        }
        start, history = 1, []
        if resume is None:
            stats = Normalization.fit(self.dataset)
        else:
            previous = load_checkpoint(resume, self.device)
            if previous["compatibility"] != compatibility:
                raise ValueError(
                    "Resume requires the same model, geometry, dataset and optimizer settings"
                )
            model.load_state_dict(previous["model_state"])
            optimizer.load_state_dict(previous["optimizer_state"])
            stats = Normalization.from_dict(previous["normalization"])
            start, history = previous["epoch"] + 1, previous["history"]
            if previous.get("stopped_early"):
                print(f"Early stopping already completed at epoch {previous['epoch']}", flush=True)
                return history
            if args.epochs is not None and start > args.epochs:
                raise ValueError(
                    f"Set training.epochs to at least {start} to continue from {resume}"
                )

        train_indices = self.dataset.splits["train"]
        val_indices = self.dataset.splits["validation"]
        print(f"Preparing geometry for {len(train_indices)} train and {len(val_indices)} validation episodes", flush=True)
        graph_stats = self.dataset.prepare(train_indices + val_indices, workers=args.cache_workers)
        print(f"geometry cache {graph_stats}", flush=True)
        provenance = {
            "manifest_sha256": self.dataset.manifest_sha256,
            "seeds": {
                name: [self.dataset.records[index]["seed"] for index in indices]
                for name, indices in self.dataset.splits.items()
            },
            "versions": {
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "numpy": np.__version__,
            },
        }
        epochs = count(start) if args.epochs is None else range(start, args.epochs + 1)
        for epoch in epochs:
            # Epoch-derived shuffling makes an epoch-boundary restart independent of prior draws.
            order = (
                np.random.default_rng([args.seed, epoch])
                .permutation(train_indices)
                .tolist()
            )
            train_loss = self._epoch(model, order, stats, optimizer)
            val_loss = self._epoch(model, val_indices, stats)
            if not np.isfinite([train_loss, val_loss]).all():
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
            history.append(
                {"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss}
            )
            best = min(history, key=lambda row: row["validation_loss"])
            patience = args.early_stopping_patience
            stopped_early = patience is not None and epoch - best["epoch"] >= patience
            selection = {
                "best_epoch": best["epoch"],
                "best_validation_loss": best["validation_loss"],
                "stopped_early": stopped_early,
            }
            payload = {
                "version": CHECKPOINT_VERSION,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "normalization": stats.to_dict(),
                "compatibility": compatibility,
                "effective_config": self.effective_config,
                "provenance": provenance,
                "history": history,
                **selection,
            }
            if patience is not None and best["epoch"] == epoch:
                with atomic_output(self.output / "best.pt") as target:
                    torch.save(payload, target)
            with atomic_output(checkpoint) as target:
                torch.save(payload, target)
            write_json(
                self.output / "training.json",
                {
                    "effective_config": self.effective_config,
                    "history": history,
                    "dataset": provenance,
                    "graph_cache": graph_stats,
                    **selection,
                },
            )
            print(
                f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}",
                flush=True,
            )
            if stopped_early:
                print(f"Early stop at epoch {epoch}; best validation epoch {best['epoch']}", flush=True)
                break
        return history
