# Graph-Recurrent VLA Plan A

Train an independent policy for each manipulation task by applying behavioral
cloning directly to a geometric graph encoder and a recurrent Mamba controller.
The first benchmark is fixed-hole ManiSkill3 `PegInsertionSide-v1` with Panda
and `pd_ee_delta_pose`. See [migration notes](docs/migration.md) for the source
mapping and [the initial layout](docs/initial_repo_str.md) for project structure.

## Run the fixed-hole benchmark

The reference setup uses Python 3.11. The simulator also needs working Vulkan
rendering and Pinocchio for CPU IK. On macOS the existing environment wrapper
looks for Homebrew MoltenVK or uses the ICD from `VK_ICD_FILENAMES`. Install
`.[test]` for training and tests without the simulator, or `.[sim,test]` for
collection and rollout as well.

```bash
uv venv --python 3.11
uv pip install -e '.[sim,test]'
source .venv/bin/activate

python -m scripts.evaluate --config configs/peg_insertion.yaml --untrained \
  --episodes 1 --horizon 3 --output outputs/wiring_smoke.json

python -m scripts.collect --config configs/peg_insertion.yaml
python -m scripts.train --config configs/peg_insertion.yaml
python -m scripts.evaluate --config configs/peg_insertion.yaml \
  --checkpoint checkpoints/peg_insertion/last.pt

python -m pytest -q
```

Run the commands from the repository root. Paths from YAML are relative to
the working directory. For a small integration run, use
`--train-episodes 1 --validation-episodes 1 --max-attempts 2` with collection
and set `training.epochs: 1` in a copy of the config. Set `paths` in that copy
to keep smoke artifacts together. Use `python -m pytest -q -m 'not simulator'`
on machines without a simulator. An untrained or short-horizon rollout checks
integration only.

To resume, increase `training.epochs` to the desired total and run
`python -m scripts.train --config configs/peg_insertion.yaml --resume checkpoints/peg_insertion/last.pt`.
Resume starts at the next epoch with the optimizer and normalization restored.
Reuse the same dataset, model, geometry and optimizer settings. The trainer
saves the effective config and epoch metrics in `training.json`. The evaluator
writes per-seed outcomes, returns, horizons, graph sizes and graph/model latency
to its configured JSON path. It rejects reset seeds used in the checkpoint's
demonstrations.

## Observation and graph

The provided configs select the shared fixed base camera used by the source
repository: world position `[0.65, -0.30, 0.65]` m, looking at
`[0.065, 0.297, 0.11]` m, with a 90-degree vertical field of view.
The camera profile is recorded in the dataset and checkpoint contracts, and
the actual camera calibration is checked when collecting or importing frames.
Datasets and checkpoints from other camera positions need separate experiment
configs and must be evaluated with the camera used to collect their data.

The benchmark adapter converts calibrated RGB-D with depth in millimetres to
metres. The graph builder backprojects using OpenCV intrinsics and the recorded
world-to-camera transform. It retains the observed surface in a configurable
world-frame workspace and picks a point near each 12 mm voxel centre. For
dense scenes deterministic farthest-point sampling reduces the result to at
most 192 nodes. RGB is recorded and checked for alignment with depth. Graph
features are derived from depth and calibration.

- A node has world XYZ in metres, a unit surface normal pointing toward the
  camera, and a mask for normals with valid image neighbors. Normals are zero
  when the local depth is missing or discontinuous.
- A receiver uses up to eight nearest distinct senders. Each edge contains
  sender XYZ minus receiver XYZ, followed by distance in metres.
- Graphs can have zero or one node. The encoder emits a zero graph latent
  for an empty frame and continues to use measured robot observations.
- Panda supplies measured joint positions (9), velocities (9) and world TCP
  position plus sign-canonicalized quaternion (7). Panda's action adapter
  uses the three translation, three rotation, and one gripper commands.
  It applies ManiSkill's unit norm limit to the rotation command.

The default policy has **988,935 trainable parameters**.

| Component | Default architecture | Parameters |
| --- | --- | ---: |
| Graph encoder | 3 edge-gated layers, width 112, concatenated mean/max readout to 256 | 403,072 |
| Feature projection | Graph 256 + robot 25 to width 192 | 54,144 |
| Mamba | 2 causal blocks, width 192, SSM state width 16, convolution width 4, expansion 2 | 506,112 |
| Action head | 192 to 128 to 7 | 25,607 |

The graph builder and model can be reused with another benchmark adapter.
Train separate weights for each task. The current observation/action codec,
expert and CLI workflow implement Panda fixed-hole only.

## Dataset and learning

Each successful seed produces one NPZ containing aligned pre-action RGB-D,
calibration, measured robot observations and bounded expert actions. The manifest
records train and validation membership, seed attempts, file hashes, simulator
configuration and expert provenance. The expert can read simulator state for
demonstration generation. The saved observation and policy use the camera and
robot fields only. The legacy Object21D/State36 exports require fresh RGB-D
collection or conversion from compatible raw frames. The loaders here accept
this repository's versioned episode format.

Graphs are cached on disk by raw episode hash and geometry configuration.
The trainer records build times, node/edge totals and cache hits. Robot and
motion normalization use only the train split. Training averages six-axis
normalized motion MSE and gripper BCE with logits over real timesteps. The two
loss terms are added. One AdamW optimizer updates the entire policy. Right
padding is masked. The controller carries state forward across training chunks
and truncates gradients at the configured chunk boundary. Each episode starts
with a fresh convolution and SSM state, including in streaming evaluation.

The reference selective scan uses portable Torch operations. Its speed and
accuracy at larger scale, GPU execution, moving-hole evaluation and other tasks
still need verification.
