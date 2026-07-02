# laser-baselines-tianshou

Reinforcement-learning baselines for a simulated laser-weeding task with
thermal safety constraints. The repository contains a self-contained simulation
environment, Tianshou-based training entry points, evaluation utilities, and
scripts for multi-seed experiments.

## Methods

The implemented learning-based policies are:

- Masked DQN
- Masked A2C
- Masked PPO
- CA-MPPO
- Set-attention MPPO

The environment exposes an action mask for invalid target selections. DQN uses
the mask through Tianshou's masked observation interface; A2C/PPO and the MPPO
variants apply the mask to actor logits.

## Repository Layout

```text
algos/       Training entry points for DQN, A2C, PPO, CA-MPPO, and SET-MPPO
configs/     YAML experiment configurations
envs/        Tianshou wrappers and environment factory
eval/        Checkpoint evaluation and metric aggregation
laserenv/    Laser-weeding simulation environment
networks/    Masked MLP, cross-attention, and set-attention networks
scripts/     Batch training, evaluation, ablation, and plotting scripts
tests/       Smoke tests and network-shape tests
```

Generated files such as checkpoints, logs, TensorBoard runs, and result tables
are intentionally excluded from the source tree.

## Installation

Python 3.9 or later is required.

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

For CUDA training, install a PyTorch build that matches your local CUDA runtime
before installing the remaining dependencies.

## Quick Smoke Test

Run the unit and smoke tests:

```bash
python -m pytest tests/ -v
```

Run a short CPU training job:

```bash
python algos/train_ca_mppo.py \
  --config configs/ca_mppo_smoke.yaml \
  --device cpu \
  --output-root checkpoints_smoke
```

## Training

The main configuration files use a 3M-step training protocol:

```text
configs/dqn_seed22_3m.yaml
configs/a2c_seed22_3m.yaml
configs/ppo_seed22_3m.yaml
configs/ca_mppo_seed22_3m.yaml
```

Example:

```bash
python algos/train_ca_mppo.py \
  --config configs/ca_mppo_seed22_3m.yaml \
  --device cuda \
  --output-root checkpoints
```

The output directory contains:

```text
checkpoints/<algorithm>_<timestamp>/
  best_policy.pt
  final_policy.pt
  train_result.json
  tb/
```

## Multi-Seed Training

`scripts/run_seed_sweep.py` derives per-seed YAML files from the seed-22
templates and runs the selected algorithms serially.

```bash
python scripts/run_seed_sweep.py \
  --seeds 22 33 42 123 2026 \
  --algorithms dqn a2c ppo ca_mppo \
  --device cuda \
  --output-root checkpoints/seed_sweep_3m
```

Use `--dry-run` to generate the manifest and derived configs without starting
training.

## Evaluation

Evaluate one checkpoint:

```bash
python eval/evaluate.py \
  --algorithm ca_mppo \
  --config configs/ca_mppo_seed22_3m.yaml \
  --checkpoint checkpoints/ca_mppo_<timestamp>/best_policy.pt \
  --device cuda \
  --episodes 200 \
  --output results/ca_mppo_eval.json
```

Evaluate multiple training seeds:

```bash
python scripts/eval_multi_seed.py \
  --algorithm ca_mppo \
  --seeds 22 33 42 123 2026 \
  --checkpoint-dir checkpoints/multi_seed_res \
  --output-dir results/multi_seed_eval/ca_mppo \
  --device cuda \
  --episodes 200 \
  --eval-time-budget 60
```

The expected checkpoint names for multi-seed evaluation are:

```text
checkpoints/multi_seed_res/<algorithm>_best_policy_seed<seed>.pt
```

## Heuristic Baselines

The heuristic baselines do not require checkpoints:

```bash
python scripts/run_baselines.py \
  --baseline all \
  --episodes 50 \
  --seed 42 \
  --output-dir baseline_results
```

## CropAndWeed-Derived Evaluation

`laserenv/cnw_data/` contains only density-group session lists and the dataset
license. It does not include CropAndWeed images or bounding-box CSV files.

For CropAndWeed-derived layouts, provide the bounding-box directory with one of:

```bash
export CNW_BBOX_DIR=/path/to/bboxes/CropAndWeed
python scripts/run_baselines.py --cnw-density low --cnw-bbox-dir "$CNW_BBOX_DIR"
```

or set `env_config.cnw_bbox_dir` in a YAML config.

Synthetic training and evaluation do not require CropAndWeed data.

## Ablations

Reward ablation:

```bash
python scripts/reward_ablation.py \
  --seeds 22 \
  --total-timesteps 500000 \
  --eval-episodes 100 \
  --device cuda
```

Structure ablation:

```bash
python scripts/structure_ablation.py \
  --seeds 22 \
  --total-timesteps 1000000 \
  --eval-episodes 100 \
  --device cuda
```

## Important Implementation Notes

- The raw environment observation ends with an action-mask tail. `MaskObsWrapper`
  converts it to `{"obs": obs_without_mask_tail, "mask": action_mask}`.
- Evaluation is deterministic by default: DQN uses `eps=0`, while actor-critic
  policies use deterministic action selection.
- Checkpoints store both policy weights and metadata, so evaluation loads them
  with `torch.load(..., weights_only=False)`.

## License

No project-level license is included in this release. Add a license file before
publishing if you want to grant explicit reuse rights.
