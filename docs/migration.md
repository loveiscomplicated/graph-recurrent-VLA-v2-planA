# Plan A migration

The destination was audited before implementation. The initial tracked files
were README, license, ignore rules and Python project metadata. Untracked
work already defined the target layout, a YAML/JSON loader, train/evaluate
entry point sketches, training/evaluation stubs and a complete ManiSkill
environment factory. There was no destination AGENTS.md or existing dataset,
model, perception, configuration or test implementation. The four simulator
modules were already identical to their source counterparts and are reused in
place. Their GT accessor remains available for diagnostics.

| Source in graph-recurrent-VLA (42e2efc) | Destination | Decision |
| --- | --- | --- |
| envs/maniskill | src/envs/maniskill | Reuse the existing destination copy. Add an RGB-D/proprioception adapter at its boundary. |
| recurrent/expert.py | src/envs/maniskill/scripted_expert.py | Migrate the fixed-hole expert only. Keep actor geometry private to demonstration generation. |
| recurrent/collect.py, data_collection/storage.py | scripts/collect.py, src/datasets | Reuse the seeded episode and atomic NPZ patterns. Capture the observation before its action and keep an explicit split and provenance. |
| visual/corner_detection/geometry.py | src/perception | Adapt calibrated depth backprojection. Replace segmentation/corner fitting with geometry-only sampling. |
| graph/gated_mpnn.py | src/models/graph | Adapt edge-gated messages and degree normalization. Replace typed nodes, confidence from tracking and Object21D heads with a global graph readout. |
| recurrent/surface_mamba.py | src/models/recurrent, src/training | Adapt the causal convolution and selective SSM, train-only normalization, and motion MSE plus gripper BCE. Drop State36 and Feature44. |
| training/surface_mamba_controller.py | src/training, scripts/train.py | Keep the joint optimizer and checkpoint lifecycle in the destination trainer. No frozen frontend or stage-specific dependency. |
| recurrent/evaluate.py | src/evaluation, scripts/evaluate.py | Use the destination evaluator and separate episode metrics. No legacy observation encoder or perturbation. |

Public interfaces use calibrated RGB-D with world-frame geometry in metres,
measured proprioception, variable-size graphs, and one aligned action per
observed timestep. The policy contains both learnable stages. The benchmark
adapter defines the Panda robot and normalized action contracts. The generic
graph and policy code can be used with other adapters and trained separately.

The existing scripts, trainer/evaluator stubs and Python metadata are
integration points. The simulator and its diagnostic GT accessor stay
independent of policy code. The package separates core Torch/NumPy/YAML
dependencies from optional simulator dependencies, and uses the existing
repository entry point layout.

The migrated source portions retain the upstream [MIT notice](../LICENSE-LK-GRVLA).
