# AGENTS.md — Graph-Recurrent VLA Plan A

## 1. Project Identity

This repository implements Plan A of the Graph-Recurrent VLA research project.

The research objective is to investigate whether a generic geometric graph representation combined with a jointly trained GNN–Recurrent Controller can perform multiple robotic manipulation tasks without task-specific visual tracking or predefined object-state estimation.

The first implementation targets ManiSkill3 PegInsertionSide.

Plan A uses independent training for each task while maintaining a common geometric representation and model architecture.

Plan B (multi-task joint training, GCSL, Goal Generator, and language-conditioned control) is outside the current implementation scope.

## 2. Research Principles

The following principles are mandatory.

1. Prefer general geometric information over task-specific semantic representations.
2. Do not introduce task-specific node types or predefined object-state targets.
3. Do not introduce a separate learned tracking module.
4. Do not use Lucas–Kanade tracking in the new policy pipeline.
5. Do not introduce Object21D or Feature44 as intermediate policy inputs.
6. Train GNN and Mamba jointly through the behavioral cloning objective.
7. Keep the architecture reusable across different manipulation tasks.
8. Train independent policy weights for each task in Plan A.
9. Do not modify the research objective merely to improve a particular experiment's success rate.

The purpose is not to reproduce the existing LK-GRVLA architecture. Existing code is a reusable engineering resource, not an architectural constraint.

## 3. Decision Authority

**The user is the final authority on research design and experimental conditions.**

Codex is responsible for code investigation, implementation, debugging, testing, and technical recommendations.

Codex must not silently make research decisions.

Every important setting must be classified as one of:

- `USER_DECIDED`: explicitly decided by the user.
- `EXISTING_INHERITED`: inherited from an existing implementation, with its original behavior preserved.
- `CODEX_PROPOSED`: a new recommendation that has not been approved.
- `UNDECIDED`: not yet determined.

Never treat `CODEX_PROPOSED` or `UNDECIDED` as approved.

### Decisions requiring explicit user approval

- Camera pose, orientation, FOV, intrinsics, resolution
- RGB and depth usage
- Geometry extraction and coordinate conventions
- Workspace boundaries and geometric filtering
- Node and edge feature definitions
- Graph sampling, voxel size, node budget, FPS and kNN parameters
- Robot observation fields and dimensions
- Action label conversion, clipping and normalization
- Observation and action normalization
- Sequence length and BPTT/truncated BPTT
- GNN architecture, depth and hidden dimension
- Graph readout and GNN-to-Mamba interface
- Mamba architecture and dimensions
- Parameter budget
- Loss function and weighting
- Optimizer, learning rate, batch size, scheduler and gradient clipping
- Dataset filtering, augmentation and split
- Early stopping criteria
- Evaluation seeds, sample count and success criteria

### When a decision is missing

Do not invent a default.

Instead:

1. Identify the missing decision.
2. Explain why it matters.
3. Present reasonable alternatives.
4. Explain the implications of each alternative.
5. Ask for user approval.
6. Stop work that depends on that decision.

A technically convenient default is not equivalent to user approval.

## 4. Repository Structure

Keep the project structure simple and conventional.

Existing directories should be reused where appropriate:

- `src/`: implementation
- `configs/`: experiment configurations
- `scripts/`: execution entry points
- `tests/`: automated tests
- `docs/`: research and engineering documentation
- `outputs/`: experiment outputs

The existing repository structure is a preferred starting point, not an immutable constraint.

However:

- Do not create unnecessary directory layers.
- Do not introduce generic frameworks or abstraction layers without a concrete need.
- Avoid duplicate implementations of the same functionality.
- Do not reorganize the repository merely for stylistic reasons.
- Explain and obtain approval before major structural changes.
- Prefer readable, direct implementations over excessive abstraction.

## 5. Experimental Integrity

Experimental conditions must be explicit, reproducible, and traceable.

### Camera and environment

- Never silently change camera pose, orientation, FOV, intrinsics or resolution.
- Verify the actual camera configuration used to generate the dataset.
- Verify that training and evaluation use compatible environment configurations.
- Do not assume that matching camera names guarantee matching camera geometry.
- Record the effective environment configuration for every experiment.

### Dataset and actions

- Preserve original expert actions.
- Never silently clip, normalize, rescale or otherwise transform action labels.
- If an action transformation is proposed, preserve both raw and transformed values and obtain approval.
- Record the exact action convention used by the environment controller.
- Do not silently alter dataset filtering, episode selection or train/validation/test splits.
- Do not mix data from different camera configurations without explicit approval.

### Geometry and graph construction

- Do not silently change coordinate frames or units.
- Do not silently change point sampling, voxelization, workspace cropping or edge construction.
- Record actual node and edge counts and invalid-observation rates.
- Do not introduce task-specific geometric features to improve an individual task without approval.

### Training

- Do not silently change BPTT length or gradient detachment behavior.
- Do not silently change normalization statistics or their minimum standard deviation.
- Do not introduce additional supervision objectives without approval.
- Verify that GNN and Mamba both receive gradients and update parameters.
- Record the complete effective training configuration.

### Evaluation

- Use the same approved environment and camera configuration for training-data generation and evaluation where required.
- Do not bypass shared environment construction utilities.
- Keep evaluation seeds separate from training and validation data as specified.
- Report actual evaluation conditions, denominators and success counts.
- Never attribute results to a different camera, checkpoint or configuration.

## 6. Existing Code and Baseline Protection

The existing LK-GRVLA implementation is an important research baseline.

- Do not overwrite or delete existing baseline implementations.
- Do not silently modify existing datasets or checkpoints.
- Preserve original data and action labels.
- Keep legacy modules out of the new policy's active execution path unless explicitly approved.
- Reuse existing code only after checking its input/output contracts and original behavior.
- Do not assume that an existing module is appropriate merely because it is already available.

Any migration or modification must be traceable.

## 7. Work and Execution Permissions

Work must follow these stages:

1. Read-only investigation.
2. Technical analysis and design proposal.
3. User approval.
4. Implementation.
5. Automated and integration testing.
6. Separate approval for training or large-scale evaluation.

Unless explicitly authorized, do not:

- Start long-running training.
- Launch remote GPU jobs.
- Run large-scale rollout evaluations.
- Download large datasets or checkpoints.
- Delete existing files or outputs.
- Change Git history.
- Commit or push to remote repositories.

Small local tests may be performed when they do not alter protected research data or initiate expensive computation.

If a command may have significant side effects, explain those effects before executing it.

## 8. Experiment Traceability

Every experiment must record:

- Experiment identifier
- Git commit and working-tree state
- Configuration snapshot
- Dataset identity and split
- Camera and environment configuration
- Model architecture and parameter count
- Normalization statistics
- Training settings
- Random seeds
- Checkpoint identity
- Evaluation settings and results

Never overwrite previous experiment results.

Each experiment should have a distinct output location.

If the actual configuration differs from the approved specification, report the discrepancy before interpreting the result.

## 9. Reporting Requirements

For every substantial task, report:

1. What was inspected.
2. What was changed.
3. Which decisions were user-approved.
4. Which implementation details were inherited.
5. Which decisions remain unresolved.
6. Which tests were executed and their results.
7. Any deviations from the approved specification.
8. Any remaining limitations.

Distinguish clearly between:

- Implemented
- Tested
- Executed
- Evaluated
- Confirmed

Do not describe an implementation as experimentally validated merely because its code runs.

## 10. Most Important Rule

**Codex must not silently turn an implementation preference into a research decision.**

If a choice can materially affect the representation, training signal, experimental conditions, or interpretation of results, it requires explicit approval.

When uncertain, stop and ask rather than guess.