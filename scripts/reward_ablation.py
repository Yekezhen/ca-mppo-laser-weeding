"""Reward ablation runner for CA-MPPO.

Usage examples:

    # Smoke run: 2 groups × 1 seed × short training × 5 eval episodes
    python scripts/reward_ablation.py --only full no_heat --seeds 22 \
      --total-timesteps 10000 --eval-episodes 5 --device cpu \
      --out-root checkpoints/reward_ablation_smoke

    # Paper-style run for all reward groups on the local GPU
    python scripts/reward_ablation.py --seeds 22 --total-timesteps 500000 \
      --eval-episodes 100 --device cuda

    # Train only groups not covered by reused full checkpoints.
    # The final table will omit `full` unless this output directory already has it.
    python scripts/reward_ablation.py --only no_heat no_time no_backlog no_v_factor no_shaping \
      --seeds 33 42 123 2026 --total-timesteps 3000000 \
      --eval-episodes 200 --device cuda \
      --out-root checkpoints/reward_ablation_5seed_train50_eval60

Outputs are written under checkpoints/reward_ablation_<timestamp>/ by default:
    eval_raw.json, summary.json, table4_reward_ablation.md,
    and one <group>_seed<seed>/ directory per training run.

Final tables always evaluate final_policy.pt on the full reward EnvConfig();
best_policy.pt is saved only as a training diagnostic artifact.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from algos.train_ca_mppo import build_ca_mppo_policy, run_ca_mppo_training
from eval.evaluate import evaluate_policy
from eval.metrics import aggregate_episodes
from laserenv import EnvConfig
from utils import build_env_config, ensure_dir, env_config_to_dict, load_yaml, resolve_output_path, save_json


ALGO_NAME = "ca_mppo"
DEFAULT_SEEDS = [22, 33, 42, 123, 2026]
DEFAULT_TOTAL_TIMESTEPS = 3_000_000
REUSE_CHECKPOINT_DIR = ROOT / "checkpoints" / "multi_seed_res"
TRAIN_ENV_OVERRIDES = {
    "time_budget": 50.0,
    "sparse_ratio": 0.5,
    "cluster_ratio": 0.4,
    "band_ratio": 0.1,
}
EVAL_ENV_OVERRIDES = {
    "time_budget": 60.0,
    "sparse_ratio": 0.35,
    "cluster_ratio": 0.5,
    "band_ratio": 0.15,
}
REUSE_GROUP_PREFIX = {
    "full": "ca_mppo",
}
ABLATIONS: dict[str, dict[str, float]] = {
    "full": {},
    "no_heat": {"heat_risk_coeff": 0.0},
    "no_time": {"lambda_time": 0.0},
    "no_backlog": {"lambda_backlog": 0.0},
    "no_v_factor": {"v_hit_floor": 1.0},
    "no_shaping": {
        "heat_risk_coeff": 0.0,
        "lambda_time": 0.0,
        "lambda_backlog": 0.0,
        "v_hit_floor": 1.0,
    },
}

SUMMARY_KEYS = [
    "avg_score",
    "avg_w_hit",
    "avg_hit",
    "avg_reward",
    "avg_max_temp",
    "avg_speed",
    "avg_overheat_rate",
    "avg_temp_safety",
    "avg_step_eff",
    "avg_time_eff",
    "avg_time",
]

TABLE_COLUMNS = [
    ("Group", "name", ""),
    ("Score", "avg_score", ".2f"),
    ("W-Hit", "avg_w_hit", ".1%"),
    ("Hit", "avg_hit", ".1%"),
    ("Reward", "avg_reward", ".2f"),
    ("MaxT", "avg_max_temp", ".2f"),
    ("Speed", "avg_speed", ".3f"),
    ("Overheat", "avg_overheat_rate", ".1%"),
    ("TempSafe", "avg_temp_safety", ".3f"),
    ("StepEff", "avg_step_eff", ".3f"),
    ("TimeEff", "avg_time_eff", ".3f"),
]


def parse_seeds(values: list[str] | None) -> list[int]:
    if not values:
        return list(DEFAULT_SEEDS)
    seeds: list[int] = []
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if part:
                seeds.append(int(part))
    return seeds


def selected_groups(only: list[str] | None) -> list[str]:
    if not only:
        return list(ABLATIONS)
    unknown = [name for name in only if name not in ABLATIONS]
    if unknown:
        raise SystemExit(f"Unknown reward ablation group(s): {', '.join(unknown)}")
    return only


def _run_dir(out_root: Path, group: str, seed: int) -> Path:
    return out_root / f"{group}_seed{seed}"


def build_train_env_config(cfg_data: dict[str, Any], overrides: dict[str, float]) -> EnvConfig:
    env_overrides = dict(cfg_data.get("env_config", {}))
    env_overrides.update(TRAIN_ENV_OVERRIDES)
    env_overrides.update(overrides)
    return build_env_config(env_overrides)


def build_eval_env_config(cfg_data: dict[str, Any]) -> EnvConfig:
    env_overrides = dict(cfg_data.get("env_config", {}))
    env_overrides.update(EVAL_ENV_OVERRIDES)
    return build_env_config(env_overrides)


def apply_training_budget(cfg_data: dict[str, Any], seed: int, total_timesteps: int) -> dict[str, Any]:
    out = copy.deepcopy(cfg_data)
    original_total = training_total_timesteps(out)
    train_cfg = out.setdefault("training", {})
    step_per_epoch = int(train_cfg["step_per_epoch"])
    if int(total_timesteps) < step_per_epoch:
        step_per_epoch = max(1, int(total_timesteps))
        train_cfg["step_per_epoch"] = step_per_epoch
        train_cfg["step_per_collect"] = min(int(train_cfg["step_per_collect"]), step_per_epoch)
        train_cfg["batch_size"] = min(int(train_cfg["batch_size"]), int(train_cfg["step_per_collect"]))
    if 0 < int(total_timesteps) < original_total:
        env_cfg = out.setdefault("env", {})
        env_cfg["num_train_envs"] = min(int(env_cfg.get("num_train_envs", 1)), 2)
        env_cfg["num_eval_envs"] = min(int(env_cfg.get("num_eval_envs", 1)), 1)
        env_cfg["num_eval_episodes"] = min(int(env_cfg.get("num_eval_episodes", 1)), 2)
    train_cfg["seed"] = int(seed)
    train_cfg["max_epoch"] = max(1, math.ceil(int(total_timesteps) / step_per_epoch))
    train_cfg["total_timesteps"] = int(total_timesteps)
    return out


def training_total_timesteps(cfg_data: dict[str, Any]) -> int:
    train_cfg = cfg_data.get("training", {})
    return int(train_cfg.get("max_epoch", 0)) * int(train_cfg.get("step_per_epoch", 0))


def reuse_checkpoint_path(group: str, seed: int, checkpoint_dir: Path) -> Path | None:
    prefix = REUSE_GROUP_PREFIX.get(group)
    if not prefix:
        return None
    path = checkpoint_dir / f"{prefix}_best_policy_seed{seed}.pt"
    return path if path.is_file() else None


def checkpoint_reuse_source(checkpoint_path: Path) -> str | None:
    if not checkpoint_path.is_file():
        return None
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    reused_from = checkpoint.get("reused_from") if isinstance(checkpoint, dict) else None
    return str(reused_from) if reused_from else None


def validate_reuse_checkpoint(
    checkpoint_path: Path,
    group: str,
    seed: int,
    expected_total_timesteps: int,
) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg_data = checkpoint.get("config", {})
    saved_env = checkpoint.get("env_config", {})
    training = cfg_data.get("training", {})
    env_cfg = cfg_data.get("env_config", {})

    checkpoint_seed = int(training.get("seed", -1))
    if checkpoint_seed != int(seed):
        raise RuntimeError(f"{checkpoint_path} seed {checkpoint_seed} != expected {seed}")

    max_epoch = int(training.get("max_epoch", 0))
    step_per_epoch = int(training.get("step_per_epoch", 0))
    total_timesteps = max_epoch * step_per_epoch
    if total_timesteps != int(expected_total_timesteps):
        raise RuntimeError(
            f"{checkpoint_path} total timesteps {total_timesteps} != expected {expected_total_timesteps}"
        )

    for key, expected in TRAIN_ENV_OVERRIDES.items():
        actual = saved_env.get(key, env_cfg.get(key))
        if actual is None or abs(float(actual) - float(expected)) > 1e-9:
            raise RuntimeError(f"{checkpoint_path} {key}={actual} != expected {expected}")

    if group != "full":
        raise RuntimeError(f"Unexpected reused reward ablation group: {group}")


def copy_checkpoint_with_metadata(source: Path, target: Path, group: str, seed: int) -> None:
    ensure_dir(target.parent)
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    checkpoint = copy.deepcopy(checkpoint)
    checkpoint["reused_from"] = str(source)
    checkpoint["ablation_group"] = group
    checkpoint["seed"] = int(seed)
    torch.save(checkpoint, target)


def train_one_run(
    group: str,
    overrides: dict[str, float],
    seed: int,
    total_timesteps: int,
    device: str,
    out_root: Path,
    config_path: Path,
    checkpoint_dir: Path,
) -> tuple[Path, str | None]:
    run_dir = _run_dir(out_root, group, seed)
    final_path = run_dir / "final_policy.pt"
    best_path = run_dir / "best_policy.pt"
    if final_path.exists():
        return final_path, checkpoint_reuse_source(final_path)
    if best_path.exists():
        raise RuntimeError(
            f"{run_dir} has best_policy.pt but no final_policy.pt; remove the run or retrain explicitly"
        )

    reuse_path = reuse_checkpoint_path(group, seed, checkpoint_dir)
    if reuse_path is not None:
        try:
            validate_reuse_checkpoint(reuse_path, group, seed, total_timesteps)
        except RuntimeError:
            if int(total_timesteps) == DEFAULT_TOTAL_TIMESTEPS:
                raise
        else:
            copy_checkpoint_with_metadata(reuse_path, final_path, group, seed)
            copy_checkpoint_with_metadata(reuse_path, best_path, group, seed)
            save_json(run_dir / "cfg_overrides.json", {
                "group": group,
                "seed": seed,
                "overrides": overrides,
                "total_timesteps": int(total_timesteps),
                "config": str(config_path),
                "reused_from": str(reuse_path),
            })
            return final_path, str(reuse_path)

    if group in REUSE_GROUP_PREFIX and int(total_timesteps) == DEFAULT_TOTAL_TIMESTEPS:
        raise RuntimeError(
            f"Missing reusable checkpoint for {group} seed {seed} in {checkpoint_dir}"
        )

    cfg_data = apply_training_budget(load_yaml(config_path), seed, total_timesteps)
    env_cfg = build_train_env_config(cfg_data, overrides)
    ensure_dir(run_dir)
    save_json(run_dir / "cfg_overrides.json", {
        "group": group,
        "seed": seed,
        "overrides": overrides,
        "env_config": env_config_to_dict(env_cfg),
        "total_timesteps": int(total_timesteps),
        "config": str(config_path),
    })
    _best_path, final_path = run_ca_mppo_training(
        cfg_data=cfg_data,
        env_cfg=env_cfg,
        run_dir=run_dir,
        device=device,
        seed=seed,
        total_timesteps=total_timesteps,
        show_progress=False,
    )
    return final_path, None



def load_policy_config(checkpoint_path: Path, fallback_cfg_data: dict[str, Any]) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg_data = checkpoint.get("config")
    return cfg_data if isinstance(cfg_data, dict) else fallback_cfg_data


def evaluate_for_reward_ablation(
    checkpoint_path: Path,
    cfg_data: dict[str, Any],
    device: str,
    n_eval_episodes: int,
    eval_seed: int,
) -> dict[str, Any]:
    policy_cfg_data = load_policy_config(checkpoint_path, cfg_data)
    eval_cfg = build_eval_env_config(policy_cfg_data)
    policy, _optim, _meta = build_ca_mppo_policy(policy_cfg_data, eval_cfg, device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    policy.load_state_dict(checkpoint["policy"])
    seed_list = [eval_seed + i for i in range(n_eval_episodes)]
    result = evaluate_policy(policy, eval_cfg, seed_list)
    return {
        "summary": aggregate_episodes(result["per_episode"]),
        "per_episode": result["per_episode"],
    }


def aggregate_group(seed_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_seeds": len(seed_summaries)}
    for key in SUMMARY_KEYS:
        values = [float(summary[key]) for summary in seed_summaries if key in summary]
        if not values:
            continue
        out[key] = float(np.mean(values))
        out[f"{key}_std"] = float(np.std(values, ddof=0))
    return out


def _format_mean_std(summary: dict[str, Any], key: str, fmt: str) -> str:
    mean = summary.get(key)
    std = summary.get(f"{key}_std")
    if mean is None:
        return "—"
    if std is None:
        std = 0.0
    return f"{mean:{fmt}} ± {std:{fmt}}"


def render_markdown_table(summary: dict[str, Any]) -> str:
    lines = [
        "# Table 4 — Reward ablation",
        "",
        f"Algorithm: `{ALGO_NAME}`",
        "",
        "| " + " | ".join(label for label, _key, _fmt in TABLE_COLUMNS) + " |",
        "| " + " | ".join("---" for _ in TABLE_COLUMNS) + " |",
    ]
    for group, group_summary in summary["groups"].items():
        cells = []
        for label, key, fmt in TABLE_COLUMNS:
            if key == "name":
                cells.append(group)
            else:
                cells.append(_format_mean_std(group_summary, key, fmt))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run CA-MPPO reward ablations")
    parser.add_argument("--config", default="configs/ca_mppo.yaml", type=str)
    parser.add_argument("--seeds", nargs="*", default=None, help="Seeds, e.g. --seeds 22 42 or --seeds 22,42")
    parser.add_argument("--total-timesteps", type=int, default=DEFAULT_TOTAL_TIMESTEPS)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-seed", type=int, default=42)
    parser.add_argument("--only", nargs="*", default=None, choices=list(ABLATIONS))
    parser.add_argument("--out-root", default=None, type=str)
    parser.add_argument("--device", default="cpu", type=str)
    parser.add_argument("--reuse-checkpoint-dir", default=str(REUSE_CHECKPOINT_DIR), type=str)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    groups = selected_groups(args.only)
    seeds = parse_seeds(args.seeds)
    config_path = (ROOT / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)
    cfg_data = load_yaml(config_path)
    checkpoint_dir = resolve_output_path(args.reuse_checkpoint_dir)

    if args.out_root:
        out_root = ensure_dir(resolve_output_path(args.out_root))
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_root = ensure_dir(ROOT / "checkpoints" / f"reward_ablation_{timestamp}")

    if args.total_timesteps != training_total_timesteps(cfg_data):
        print(
            "[reward_ablation] warning: --total-timesteps differs from config budget; "
            "reused checkpoints must match --total-timesteps",
            file=sys.stderr,
        )

    eval_raw_path = out_root / "eval_raw.json"
    eval_raw: dict[str, Any]
    if eval_raw_path.exists():
        eval_raw = json.loads(eval_raw_path.read_text(encoding="utf-8"))
    else:
        eval_raw = {
            "algorithm": ALGO_NAME,
            "config": str(config_path),
            "total_timesteps": int(args.total_timesteps),
            "eval_episodes": int(args.eval_episodes),
            "eval_seed": int(args.eval_seed),
            "reuse_checkpoint_dir": str(checkpoint_dir),
            "train_env_overrides": TRAIN_ENV_OVERRIDES,
            "eval_env_overrides": EVAL_ENV_OVERRIDES,
            "groups": {},
        }

    for group in groups:
        group_runs = eval_raw.setdefault("groups", {}).setdefault(group, {})
        for seed in seeds:
            seed_key = str(seed)
            if seed_key in group_runs:
                continue
            checkpoint_path, reused_from = train_one_run(
                group=group,
                overrides=ABLATIONS[group],
                seed=seed,
                total_timesteps=int(args.total_timesteps),
                device=args.device,
                out_root=out_root,
                config_path=config_path,
                checkpoint_dir=checkpoint_dir,
            )
            eval_result = evaluate_for_reward_ablation(
                checkpoint_path=checkpoint_path,
                cfg_data=cfg_data,
                device=args.device,
                n_eval_episodes=int(args.eval_episodes),
                eval_seed=int(args.eval_seed),
            )
            group_runs[seed_key] = {
                "checkpoint": str(checkpoint_path),
                "reused_from": reused_from,
                "summary": eval_result["summary"],
                "per_episode": eval_result["per_episode"],
            }
            save_json(eval_raw_path, eval_raw)

    summary = {
        "algorithm": ALGO_NAME,
        "n_eval_episodes": int(args.eval_episodes),
        "seeds": seeds,
        "groups": {},
    }
    for group in groups:
        seed_summaries = [
            run["summary"]
            for seed, run in sorted(eval_raw["groups"].get(group, {}).items(), key=lambda kv: int(kv[0]))
            if int(seed) in seeds
        ]
        summary["groups"][group] = aggregate_group(seed_summaries)

    save_json(out_root / "summary.json", summary)
    (out_root / "table4_reward_ablation.md").write_text(render_markdown_table(summary), encoding="utf-8")
    print(f"[reward_ablation] wrote {out_root}")


if __name__ == "__main__":
    main()
