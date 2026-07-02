"""Field-derived CropAndWeed density evaluation.

This script evaluates trained learning-based policies on CropAndWeed-derived
session layouts. For each density level and training seed, it runs a fixed
number of evaluation episodes in total. Each episode is assigned to one real
CropAndWeed session from the corresponding density group, so the protocol stays
aligned with the synthetic density study: 200 episodes per seed, 60 s budget,
and matched checkpoint seeds.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algos.train_a2c import build_a2c_policy
from algos.train_ca_mppo import build_ca_mppo_policy, build_set_attn_mppo_policy
from algos.train_dqn import build_dqn_policy
from algos.train_ppo import build_ppo_policy
from eval.evaluate import evaluate_policy
from eval.metrics import aggregate_episodes
from laserenv.cnw_weed_loader import DENSITY_RANGES, load_density_sessions
from utils import DEFAULT_EVAL_SEEDS, build_env_config, ensure_dir, load_yaml, resolve_output_path, save_json


DEFAULT_ALGORITHMS = ["dqn", "a2c", "ppo", "set_attn_mppo", "ca_mppo"]
DEFAULT_DENSITIES = ["low", "medium", "high"]
DEFAULT_TRAIN_SEEDS = [22, 33, 42, 123, 2026]
DEFAULT_EPISODES = 200
DEFAULT_EVAL_TIME_BUDGET = 60.0
DEFAULT_BBOX_DIR = os.environ.get("CNW_BBOX_DIR", "")
DEFAULT_SET_CHECKPOINT_ROOT = (
    ROOT / "checkpoints" / "structure_ablation_set_self_attn_5seed_train50_eval60_final"
)

ALGO_CONFIGS = {
    "dqn": ROOT / "configs" / "dqn_seed22_3m.yaml",
    "a2c": ROOT / "configs" / "a2c_seed22_3m.yaml",
    "ppo": ROOT / "configs" / "ppo_seed22_3m.yaml",
    "ca_mppo": ROOT / "configs" / "ca_mppo_seed22_3m.yaml",
    "set_attn_mppo": ROOT / "configs" / "set_attn_mppo.yaml",
}

GLOBAL_METRICS = [
    "avg_score",
    "avg_reward",
    "avg_hit",
    "avg_w_hit",
    "weighted_move_eff",
    "avg_max_temp",
    "avg_mean_temp",
    "avg_temp_safety",
    "avg_time",
    "avg_time_eff",
]


def parse_int_values(values: list[str] | None, default: list[int]) -> list[int]:
    if not values:
        return list(default)
    parsed: list[int] = []
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if part:
                parsed.append(int(part))
    if len(set(parsed)) != len(parsed):
        raise SystemExit(f"Duplicate seeds are not allowed: {parsed}")
    return parsed


def parse_choice_values(values: list[str] | None, default: list[str], choices: set[str], kind: str) -> list[str]:
    if not values:
        return list(default)
    parsed: list[str] = []
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if part:
                parsed.append(part)
    unknown = [value for value in parsed if value not in choices]
    if unknown:
        raise SystemExit(f"Unknown {kind}: {unknown}; choices: {sorted(choices)}")
    if len(set(parsed)) != len(parsed):
        raise SystemExit(f"Duplicate {kind} values are not allowed: {parsed}")
    return parsed


def checkpoint_path(checkpoint_dir: Path, set_checkpoint_root: Path, algorithm: str, seed: int) -> Path:
    if algorithm == "set_attn_mppo":
        return set_checkpoint_root / f"set_self_attn_seed{seed}" / "best_policy.pt"
    return checkpoint_dir / f"{algorithm}_best_policy_seed{seed}.pt"


def validate_checkpoint(path: Path, expected_seed: int) -> None:
    if not path.is_file():
        raise SystemExit(f"Missing checkpoint: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg_data = checkpoint.get("config") if isinstance(checkpoint, dict) else None
    if not isinstance(cfg_data, dict):
        raise SystemExit(f"Checkpoint has no config metadata: {path}")
    actual_seed = int(cfg_data.get("training", {}).get("seed", -1))
    if actual_seed != int(expected_seed):
        raise SystemExit(
            f"Checkpoint seed mismatch: {path} has training.seed={actual_seed}, "
            f"expected {expected_seed}"
        )


def write_eval_seeds(path: Path, episodes: int) -> list[int]:
    if path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            seeds = json.load(f)
        return [int(seed) for seed in seeds[:episodes]]
    if episodes <= len(DEFAULT_EVAL_SEEDS):
        seeds = DEFAULT_EVAL_SEEDS[:episodes]
    else:
        seeds = [42 + i for i in range(episodes)]
    save_json(path, seeds)
    return seeds


def make_episode_plan(density: str, eval_seeds: list[int], plan_seed: int) -> list[dict[str, Any]]:
    sessions = load_density_sessions(density)
    if not sessions:
        raise SystemExit(f"No CropAndWeed sessions found for density={density!r}")

    rng = np.random.default_rng(plan_seed + {"low": 101, "medium": 202, "high": 303}[density])
    shuffled = list(sessions)
    rng.shuffle(shuffled)

    chosen: list[str] = []
    while len(chosen) < len(eval_seeds):
        cycle = list(shuffled)
        rng.shuffle(cycle)
        chosen.extend(cycle)
    chosen = chosen[:len(eval_seeds)]

    return [
        {"episode": idx, "eval_seed": int(seed), "session": session}
        for idx, (seed, session) in enumerate(zip(eval_seeds, chosen))
    ]


def group_plan_by_session(plan: list[dict[str, Any]]) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for item in plan:
        grouped[str(item["session"])].append(int(item["eval_seed"]))
    return dict(grouped)


def write_eval_config(
    algorithm: str,
    output_dir: Path,
    eval_time_budget: float,
    cnw_bbox_dir: str,
) -> Path:
    base_config = load_yaml(ALGO_CONFIGS[algorithm])
    eval_config = copy.deepcopy(base_config)
    env_config = eval_config.setdefault("env_config", {})
    env_config.update({
        "cnw_session": "",
        "cnw_bbox_dir": cnw_bbox_dir,
        "time_budget": float(eval_time_budget),
    })

    config_dir = ensure_dir(output_dir / "_configs")
    out_path = config_dir / f"{algorithm}_eval_cnw_field_time{eval_time_budget:g}.yaml"
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(eval_config, f, sort_keys=False, allow_unicode=True)
    return out_path


def build_policy(algorithm: str, config_path: Path, checkpoint: Path, device: str, cnw_bbox_dir: str, time_budget: float):
    cfg_data = load_yaml(config_path)
    env_cfg = build_env_config(cfg_data.get("env_config", {}))
    env_cfg = dataclasses.replace(
        env_cfg,
        cnw_session="",
        cnw_bbox_dir=cnw_bbox_dir,
        time_budget=float(time_budget),
    )

    if algorithm == "dqn":
        policy, _optim, _meta = build_dqn_policy(cfg_data, env_cfg, device)
    elif algorithm == "a2c":
        policy, _optim, _meta = build_a2c_policy(cfg_data, env_cfg, device)
    elif algorithm == "ppo":
        policy, _optim, _meta = build_ppo_policy(cfg_data, env_cfg, device)
    elif algorithm == "ca_mppo":
        policy, _optim, _meta = build_ca_mppo_policy(cfg_data, env_cfg, device)
    elif algorithm == "set_attn_mppo":
        policy, _optim, _meta = build_set_attn_mppo_policy(cfg_data, env_cfg, device)
    else:
        raise SystemExit(f"Unsupported algorithm: {algorithm}")

    state = torch.load(checkpoint, map_location=device, weights_only=False)
    policy.load_state_dict(state["policy"])
    return policy, env_cfg


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values))


def sample_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = mean(values)
    return float(math.sqrt(sum((value - mu) ** 2 for value in values) / (len(values) - 1)))


def aggregate_seed_metrics(per_seed_metrics: dict[int, dict[str, float]]) -> dict[str, dict[str, Any]]:
    keys = sorted(set().union(*(metrics.keys() for metrics in per_seed_metrics.values())))
    aggregate: dict[str, dict[str, Any]] = {}
    for key in keys:
        values_by_seed = {
            str(seed): metrics[key]
            for seed, metrics in per_seed_metrics.items()
            if key in metrics
        }
        values = list(values_by_seed.values())
        aggregate[key] = {
            "mean": mean(values),
            "std": sample_std(values),
            "values_by_seed": values_by_seed,
        }
    return aggregate


def metric_pair(data: dict[str, dict[str, Any]], metric: str) -> str:
    if metric not in data:
        return "n/a"
    return f"{data[metric]['mean']:.6g} ± {data[metric]['std']:.6g}"


def write_summary_md(path: Path, payload: dict[str, Any]) -> None:
    aggregate = payload["aggregate"]
    seeds = payload["training_seeds"]
    lines = [
        f"# CNW field-derived density summary: {payload['density']} / {payload['algorithm']}",
        "",
        f"Sessions available: {payload['num_available_sessions']}",
        f"Sessions sampled: {payload['num_sampled_sessions']}",
        f"Episodes per seed: {payload['episodes_per_seed']}",
        f"Training seeds: {', '.join(str(seed) for seed in seeds)}",
        "",
    ]
    header = ["metric", "mean", "std", *[f"seed{seed}" for seed in seeds]]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for key, data in aggregate.items():
        values_by_seed = data["values_by_seed"]
        row = [
            key,
            f"{data['mean']:.6g}",
            f"{data['std']:.6g}",
            *[f"{values_by_seed.get(str(seed), float('nan')):.6g}" for seed in seeds],
        ]
        lines.append("| " + " | ".join(row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_global_summary_md(path: Path, global_summary: dict[str, Any]) -> None:
    lines = [
        "# Field-derived CropAndWeed density evaluation summary",
        "",
        f"Episodes per seed and density: {global_summary['episodes_per_seed']}",
        f"Training seeds: {', '.join(str(seed) for seed in global_summary['training_seeds'])}",
        f"Eval time budget: {global_summary['eval_time_budget']} s",
        f"Session sampling seed: {global_summary['session_plan_seed']}",
        "",
    ]
    header = ["density", "available sessions", "sampled sessions", "algorithm", *GLOBAL_METRICS]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for density in global_summary["densities"]:
        density_payload = global_summary["densities"][density]
        for algorithm in global_summary["algorithms"]:
            algo_payload = density_payload["algorithms"].get(algorithm)
            if not algo_payload:
                continue
            aggregate = algo_payload["aggregate"]
            row = [
                density,
                str(density_payload["num_available_sessions"]),
                str(algo_payload["num_sampled_sessions"]),
                algorithm,
                *[metric_pair(aggregate, metric) for metric in GLOBAL_METRICS],
            ]
            lines.append("| " + " | ".join(row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_one_seed(
    algorithm: str,
    policy,
    base_env_cfg,
    plan: list[dict[str, Any]],
) -> dict[str, Any]:
    per_episode: list[dict[str, Any]] = []
    for session, session_seeds in group_plan_by_session(plan).items():
        session_cfg = dataclasses.replace(base_env_cfg, cnw_session=session)
        result = evaluate_policy(policy, session_cfg, session_seeds, session=session)
        per_episode.extend(result["per_episode"])
    per_episode.sort(key=lambda item: (str(item["session"]), int(item.get("total_weeds", 0))))
    return {
        "algorithm": algorithm,
        "num_episodes": len(per_episode),
        "metrics": aggregate_episodes(per_episode),
        "per_episode": per_episode,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate learning policies on field-derived CropAndWeed density groups")
    parser.add_argument("--algorithms", nargs="*", default=None, help="Algorithms: dqn a2c ppo set_attn_mppo ca_mppo")
    parser.add_argument("--densities", nargs="*", default=None, help="Density levels: low medium high")
    parser.add_argument("--seeds", nargs="*", default=None, help="Training seeds, e.g. --seeds 22 33 42 123 2026")
    parser.add_argument("--episodes", default=DEFAULT_EPISODES, type=int, help="Episodes per training seed and density")
    parser.add_argument("--eval-time-budget", default=DEFAULT_EVAL_TIME_BUDGET, type=float)
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints" / "multi_seed_res"), type=str)
    parser.add_argument("--set-checkpoint-root", default=str(DEFAULT_SET_CHECKPOINT_ROOT), type=str)
    parser.add_argument("--cnw-bbox-dir", default=DEFAULT_BBOX_DIR, type=str)
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "cnw_field_density_time60_200eps_5seeds"), type=str)
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--python", default=sys.executable, type=str, help="Recorded for provenance only")
    parser.add_argument("--eval-seeds", default=None, type=str, help="Optional eval seed JSON; generated under output-dir when omitted")
    parser.add_argument("--session-plan-seed", default=20260526, type=int)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    algorithms = parse_choice_values(args.algorithms, DEFAULT_ALGORITHMS, set(ALGO_CONFIGS), "algorithm")
    densities = parse_choice_values(args.densities, DEFAULT_DENSITIES, set(DENSITY_RANGES), "density")
    train_seeds = parse_int_values(args.seeds, DEFAULT_TRAIN_SEEDS)
    if args.episodes <= 0:
        raise SystemExit(f"--episodes must be positive, got {args.episodes}")

    checkpoint_dir = resolve_output_path(args.checkpoint_dir)
    set_checkpoint_root = resolve_output_path(args.set_checkpoint_root)
    output_dir = ensure_dir(resolve_output_path(args.output_dir))
    eval_seeds_path = resolve_output_path(args.eval_seeds) if args.eval_seeds else output_dir / f"eval_seeds_{args.episodes}.json"
    eval_seeds = write_eval_seeds(eval_seeds_path, args.episodes)

    plans = {
        density: make_episode_plan(density, eval_seeds, int(args.session_plan_seed))
        for density in densities
    }

    manifest_tasks: list[dict[str, Any]] = []
    for density in densities:
        for algorithm in algorithms:
            algorithm_dir = ensure_dir(output_dir / density / algorithm)
            config_path = write_eval_config(algorithm, algorithm_dir, args.eval_time_budget, args.cnw_bbox_dir)
            for seed in train_seeds:
                checkpoint = checkpoint_path(checkpoint_dir, set_checkpoint_root, algorithm, seed)
                validate_checkpoint(checkpoint, seed)
                output_path = algorithm_dir / "per_seed" / f"{algorithm}_seed{seed}_cnw_{density}.json"
                task = {
                    "density": density,
                    "algorithm": algorithm,
                    "seed": seed,
                    "checkpoint": str(checkpoint),
                    "config": str(config_path),
                    "output": str(output_path),
                    "episodes": int(args.episodes),
                    "num_available_sessions": len(load_density_sessions(density)),
                    "num_sampled_sessions": len({item["session"] for item in plans[density]}),
                }
                manifest_tasks.append(task)

    manifest = {
        "description": "Field-derived CropAndWeed density evaluation with fixed episodes per seed and sampled real sessions.",
        "algorithms": algorithms,
        "densities": densities,
        "training_seeds": train_seeds,
        "episodes_per_seed": int(args.episodes),
        "eval_time_budget": float(args.eval_time_budget),
        "device": args.device,
        "python": args.python,
        "checkpoint_dir": str(checkpoint_dir),
        "set_checkpoint_root": str(set_checkpoint_root),
        "cnw_bbox_dir": args.cnw_bbox_dir,
        "eval_seeds": str(eval_seeds_path),
        "session_plan_seed": int(args.session_plan_seed),
        "density_ranges": {density: list(DENSITY_RANGES[density]) for density in densities},
        "plans": plans,
        "tasks": manifest_tasks,
        "dry_run": bool(args.dry_run),
    }
    save_json(output_dir / "manifest.json", manifest)

    print(f"[cnw_field_density] output_dir: {output_dir}")
    print(f"[cnw_field_density] tasks: {len(manifest_tasks)}")
    for density in densities:
        sessions = load_density_sessions(density)
        sampled = len({item["session"] for item in plans[density]})
        print(f"  {density}: available_sessions={len(sessions)}, sampled_sessions={sampled}, episodes={len(plans[density])}")
    if args.dry_run:
        print("[cnw_field_density] dry-run only; no evaluation started")
        return 0

    global_summary = {
        "algorithms": algorithms,
        "densities": {},
        "training_seeds": train_seeds,
        "episodes_per_seed": int(args.episodes),
        "eval_time_budget": float(args.eval_time_budget),
        "checkpoint_dir": str(checkpoint_dir),
        "set_checkpoint_root": str(set_checkpoint_root),
        "cnw_bbox_dir": args.cnw_bbox_dir,
        "eval_seeds": str(eval_seeds_path),
        "session_plan_seed": int(args.session_plan_seed),
    }

    for density in densities:
        density_payload = {
            "density_range": list(DENSITY_RANGES[density]),
            "num_available_sessions": len(load_density_sessions(density)),
            "episode_plan": plans[density],
            "algorithms": {},
        }
        for algorithm in algorithms:
            algorithm_dir = ensure_dir(output_dir / density / algorithm)
            per_seed_dir = ensure_dir(algorithm_dir / "per_seed")
            config_path = Path(next(task["config"] for task in manifest_tasks if task["density"] == density and task["algorithm"] == algorithm))

            per_seed_metrics: dict[int, dict[str, float]] = {}
            for seed in train_seeds:
                output_path = per_seed_dir / f"{algorithm}_seed{seed}_cnw_{density}.json"
                if args.skip_existing and output_path.is_file():
                    print(f"[cnw_field_density] skip existing {density} {algorithm} seed{seed}: {output_path}", flush=True)
                    with open(output_path, "r", encoding="utf-8") as f:
                        payload = json.load(f)
                    per_seed_metrics[seed] = {
                        key: float(value)
                        for key, value in payload["metrics"].items()
                        if isinstance(value, (int, float)) and not isinstance(value, bool)
                    }
                    continue

                checkpoint = checkpoint_path(checkpoint_dir, set_checkpoint_root, algorithm, seed)
                print(f"[cnw_field_density] start {density} {algorithm} seed{seed}", flush=True)
                policy, env_cfg = build_policy(
                    algorithm,
                    config_path,
                    checkpoint,
                    args.device,
                    args.cnw_bbox_dir,
                    args.eval_time_budget,
                )
                seed_payload = evaluate_one_seed(algorithm, policy, env_cfg, plans[density])
                seed_payload.update({
                    "density": density,
                    "checkpoint": str(checkpoint),
                    "config": str(config_path),
                    "episode_plan": plans[density],
                })
                save_json(output_path, seed_payload)
                per_seed_metrics[seed] = {
                    key: float(value)
                    for key, value in seed_payload["metrics"].items()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                }
                print(f"[cnw_field_density] wrote {output_path}", flush=True)

            aggregate = aggregate_seed_metrics(per_seed_metrics)
            summary = {
                "density": density,
                "density_range": list(DENSITY_RANGES[density]),
                "algorithm": algorithm,
                "training_seeds": train_seeds,
                "episodes_per_seed": int(args.episodes),
                "eval_time_budget": float(args.eval_time_budget),
                "num_available_sessions": len(load_density_sessions(density)),
                "num_sampled_sessions": len({item["session"] for item in plans[density]}),
                "per_seed": per_seed_metrics,
                "aggregate": aggregate,
            }
            save_json(algorithm_dir / "summary.json", summary)
            write_summary_md(algorithm_dir / "summary.md", summary)
            density_payload["algorithms"][algorithm] = {
                "summary": str(algorithm_dir / "summary.json"),
                "num_sampled_sessions": summary["num_sampled_sessions"],
                "aggregate": aggregate,
            }

        global_summary["densities"][density] = density_payload

    save_json(output_dir / "global_summary.json", global_summary)
    write_global_summary_md(output_dir / "global_summary.md", global_summary)
    print(f"[cnw_field_density] global summary: {output_dir / 'global_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
