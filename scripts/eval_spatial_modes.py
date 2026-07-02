# 多空间分布模式评估脚本使用说明
#
# 用途：
#   使用 checkpoints/multi_seed_res 中已经训练好的四个算法 checkpoint，
#   在三种固定空间分布模式下重新评估，然后对训练 seed 22 / 42 / 2026
#   的结果取均值和标准差。这个脚本只做 evaluate 编排和结果汇总，
#   不改 eval/evaluate.py 的评估逻辑，也不改训练 checkpoint。
#
# 三种空间分布模式：
#   1) sparse  : sparse/cluster/band = 1.0 / 0.0 / 0.0，50 株杂草均匀散布。
#   2) cluster : sparse/cluster/band = 0.0 / 1.0 / 0.0，簇内高斯发散，sigma=0.10m。
#   3) band    : sparse/cluster/band = 0.0 / 0.0 / 1.0，50 株杂草按带状密集分布。
#
# 默认评估口径：
#   - algorithms       : dqn, a2c, ppo, ca_mppo
#   - training seeds   : 22, 42, 2026
#   - checkpoint dir   : checkpoints/multi_seed_res
#   - eval episodes    : 200
#   - eval time_budget : 60s
#   - weed count       : 50 株/episode
#   - cluster_radius   : 0.10m
#
# 正式运行：
#   python scripts/eval_spatial_modes.py \
#     --algorithms dqn a2c ppo ca_mppo \
#     --seeds 22 42 2026 \
#     --checkpoint-dir checkpoints/multi_seed_res \
#     --output-dir results/spatial_modes_eval_time60_200eps_50weeds \
#     --device cuda \
#     --episodes 200 \
#     --eval-time-budget 60 \
#     --weed-count 50 \
#     --python python
#
# dry-run 检查任务矩阵和派生配置，不启动 evaluate：
#   python scripts/eval_spatial_modes.py \
#     --dry-run \
#     --device cpu \
#     --episodes 3 \
#     --output-dir .test_outputs/eval_spatial_modes_dry_run \
#     --python python
#
# 输出结构：
#   results/spatial_modes_eval_time60_200eps_50weeds/
#   ├── eval_seeds_200.json
#   ├── manifest.json
#   ├── global_summary.json
#   ├── global_summary.md
#   ├── sparse/<algorithm>/summary.json 和 summary.md
#   ├── cluster/<algorithm>/summary.json 和 summary.md
#   └── band/<algorithm>/summary.json 和 summary.md
#
# 每个 <mode>/<algorithm>/summary.json 会保存该算法在该分布下三个训练 seed 的
# per-seed metrics、mean、sample std；global_summary.md 会把关键指标整理成总表。

from __future__ import annotations

import argparse
import copy
import json
import math
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import DEFAULT_EVAL_SEEDS, ensure_dir, load_yaml, resolve_output_path, save_json


DEFAULT_ALGORITHMS = ["dqn", "a2c", "ppo", "ca_mppo"]
DEFAULT_TRAIN_SEEDS = [22, 42, 2026]
DEFAULT_EPISODES = 200
DEFAULT_EVAL_TIME_BUDGET = 60.0
DEFAULT_WEED_COUNT = 50
DEFAULT_CLUSTER_RADIUS = 0.10

ALGO_SPECS = {
    "dqn": ROOT / "configs" / "dqn_seed22_3m.yaml",
    "a2c": ROOT / "configs" / "a2c_seed22_3m.yaml",
    "ppo": ROOT / "configs" / "ppo_seed22_3m.yaml",
    "ca_mppo": ROOT / "configs" / "ca_mppo_seed22_3m.yaml",
    "set_attn_mppo": ROOT / "configs" / "set_attn_mppo.yaml",
}

SPATIAL_MODES = {
    "sparse": {
        "label": "Sparse uniform",
        "sparse_ratio": 1.0,
        "cluster_ratio": 0.0,
        "band_ratio": 0.0,
    },
    "cluster": {
        "label": "Clustered Gaussian",
        "sparse_ratio": 0.0,
        "cluster_ratio": 1.0,
        "band_ratio": 0.0,
        "cluster_radius": DEFAULT_CLUSTER_RADIUS,
    },
    "band": {
        "label": "Dense band",
        "sparse_ratio": 0.0,
        "cluster_ratio": 0.0,
        "band_ratio": 1.0,
    },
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


def checkpoint_path(checkpoint_dir: Path, algorithm: str, seed: int) -> Path:
    return checkpoint_dir / f"{algorithm}_best_policy_seed{seed}.pt"


def validate_checkpoint(path: Path, expected_seed: int) -> None:
    if not path.is_file():
        raise SystemExit(f"Missing checkpoint: {path}")

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise SystemExit(f"Failed to read checkpoint metadata: {path}: {exc}") from exc

    cfg_data = checkpoint.get("config") if isinstance(checkpoint, dict) else None
    if not isinstance(cfg_data, dict):
        raise SystemExit(f"Checkpoint has no config metadata: {path}")

    training = cfg_data.get("training", {})
    actual_seed = int(training.get("seed", -1))
    if actual_seed != int(expected_seed):
        raise SystemExit(
            f"Checkpoint seed mismatch: {path} has training.seed={actual_seed}, "
            f"expected {expected_seed}"
        )


def validate_mode(mode_name: str, mode_data: dict[str, Any]) -> None:
    ratio_sum = (
        float(mode_data["sparse_ratio"])
        + float(mode_data["cluster_ratio"])
        + float(mode_data["band_ratio"])
    )
    if abs(ratio_sum - 1.0) > 1e-9:
        raise SystemExit(f"Spatial mode {mode_name} ratios must sum to 1.0, got {ratio_sum}")


def write_eval_config(
    algorithm: str,
    mode_name: str,
    mode_data: dict[str, Any],
    algorithm_dir: Path,
    eval_time_budget: float,
    weed_count: int,
) -> Path:
    validate_mode(mode_name, mode_data)
    base_config = load_yaml(ALGO_SPECS[algorithm])
    eval_config = copy.deepcopy(base_config)
    env_config = eval_config.setdefault("env_config", {})
    env_config.update({
        "cnw_session": "",
        "time_budget": float(eval_time_budget),
        "num_weeds": int(weed_count),
        "num_weeds_min": int(weed_count),
        "num_weeds_max": int(weed_count),
        "sparse_ratio": float(mode_data["sparse_ratio"]),
        "cluster_ratio": float(mode_data["cluster_ratio"]),
        "band_ratio": float(mode_data["band_ratio"]),
        "cluster_radius": float(mode_data.get("cluster_radius", DEFAULT_CLUSTER_RADIUS)),
    })

    config_dir = ensure_dir(algorithm_dir / "_configs")
    out_path = config_dir / f"{algorithm}_eval_{mode_name}_time{eval_time_budget:g}_{weed_count}weeds.yaml"
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(eval_config, f, sort_keys=False, allow_unicode=True)
    return out_path


def write_eval_seeds(path: Path, episodes: int) -> Path:
    if path.is_file():
        return path
    if episodes <= len(DEFAULT_EVAL_SEEDS):
        seeds = DEFAULT_EVAL_SEEDS[:episodes]
    else:
        seeds = [42 + i for i in range(episodes)]
    save_json(path, seeds)
    return path


def build_eval_command(
    python_bin: str,
    algorithm: str,
    config_path: Path,
    checkpoint: Path,
    device: str,
    episodes: int,
    eval_seeds_path: Path,
    output_path: Path,
) -> list[str]:
    return [
        python_bin,
        str(ROOT / "eval" / "evaluate.py"),
        "--algorithm",
        algorithm,
        "--config",
        str(config_path),
        "--checkpoint",
        str(checkpoint),
        "--device",
        device,
        "--episodes",
        str(episodes),
        "--eval-seeds",
        str(eval_seeds_path),
        "--output",
        str(output_path),
    ]


def run_eval(command: list[str], log_path: Path) -> None:
    ensure_dir(log_path.parent)
    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write("$ " + shlex.join(command) + "\n\n")
        log_file.flush()
        proc = subprocess.Popen(command, cwd=ROOT, stdout=log_file, stderr=subprocess.STDOUT)
        returncode = proc.wait()
    if returncode != 0:
        raise SystemExit(f"Evaluate failed with code {returncode}; see {log_path}")


def load_metrics(path: Path) -> dict[str, float]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        raise SystemExit(f"Missing metrics in eval output: {path}")
    return {
        key: float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values))


def sample_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = mean(values)
    return float(math.sqrt(sum((value - mu) ** 2 for value in values) / (len(values) - 1)))


def aggregate_metrics(per_seed_metrics: dict[int, dict[str, float]]) -> dict[str, dict[str, Any]]:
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


def write_summary_md(path: Path, title: str, train_seeds: list[int], aggregate: dict[str, dict[str, Any]]) -> None:
    lines = [
        f"# {title}",
        "",
        f"Training seeds: {', '.join(str(seed) for seed in train_seeds)}",
        "",
    ]
    header = ["metric", "mean", "std", *[f"seed{seed}" for seed in train_seeds]]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for key, data in aggregate.items():
        values_by_seed = data["values_by_seed"]
        row = [
            key,
            f"{data['mean']:.6g}",
            f"{data['std']:.6g}",
            *[f"{values_by_seed.get(str(seed), float('nan')):.6g}" for seed in train_seeds],
        ]
        lines.append("| " + " | ".join(row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def metric_pair(data: dict[str, dict[str, Any]], metric: str) -> str:
    if metric not in data:
        return "n/a"
    return f"{data[metric]['mean']:.6g} ± {data[metric]['std']:.6g}"


def write_global_summary_md(path: Path, global_summary: dict[str, Any]) -> None:
    lines = [
        "# Spatial mode evaluation summary",
        "",
        f"Episodes per seed: {global_summary['episodes']}",
        f"Training seeds: {', '.join(str(seed) for seed in global_summary['training_seeds'])}",
        f"Eval time budget: {global_summary['eval_time_budget']} s",
        f"Weed count per episode: {global_summary['weed_count']}",
        "",
    ]
    header = ["mode", "algorithm", *GLOBAL_METRICS]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for mode_name, mode_payload in global_summary["modes"].items():
        for algorithm, algo_payload in mode_payload["algorithms"].items():
            aggregate = algo_payload["aggregate"]
            row = [mode_name, algorithm, *[metric_pair(aggregate, metric) for metric in GLOBAL_METRICS]]
            lines.append("| " + " | ".join(row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate algorithms across sparse/cluster/band spatial modes")
    parser.add_argument("--algorithms", nargs="*", default=None, help="Algorithms, e.g. --algorithms dqn ppo or dqn,ppo")
    parser.add_argument("--modes", nargs="*", default=None, help="Spatial modes: sparse, cluster, band")
    parser.add_argument("--seeds", nargs="*", default=None, help="Training seeds, e.g. --seeds 22 42 2026")
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints" / "multi_seed_res"), type=str)
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "spatial_modes_eval_time60_200eps_50weeds"), type=str)
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--episodes", default=DEFAULT_EPISODES, type=int)
    parser.add_argument("--eval-time-budget", default=DEFAULT_EVAL_TIME_BUDGET, type=float)
    parser.add_argument("--weed-count", default=DEFAULT_WEED_COUNT, type=int)
    parser.add_argument("--eval-seeds", default=None, type=str, help="Optional eval seed JSON; generated under output-dir when omitted")
    parser.add_argument("--python", default=sys.executable, type=str)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    algorithms = parse_choice_values(args.algorithms, DEFAULT_ALGORITHMS, set(ALGO_SPECS), "algorithm")
    modes = parse_choice_values(args.modes, list(SPATIAL_MODES), set(SPATIAL_MODES), "spatial mode")
    train_seeds = parse_int_values(args.seeds, DEFAULT_TRAIN_SEEDS)

    if int(args.weed_count) <= 0:
        raise SystemExit(f"--weed-count must be positive, got {args.weed_count}")
    if int(args.episodes) <= 0:
        raise SystemExit(f"--episodes must be positive, got {args.episodes}")

    checkpoint_dir = resolve_output_path(args.checkpoint_dir)
    output_dir = ensure_dir(resolve_output_path(args.output_dir))
    eval_seeds_path = resolve_output_path(args.eval_seeds) if args.eval_seeds else output_dir / f"eval_seeds_{args.episodes}.json"
    eval_seeds_path = write_eval_seeds(eval_seeds_path, args.episodes)

    manifest_tasks: list[dict[str, Any]] = []
    grouped_tasks: dict[str, dict[str, list[dict[str, Any]]]] = {mode: {} for mode in modes}

    for mode_name in modes:
        mode_data = SPATIAL_MODES[mode_name]
        for algorithm in algorithms:
            algorithm_dir = ensure_dir(output_dir / mode_name / algorithm)
            per_seed_dir = ensure_dir(algorithm_dir / "per_seed")
            log_dir = ensure_dir(algorithm_dir / "_logs")
            config_path = write_eval_config(
                algorithm,
                mode_name,
                mode_data,
                algorithm_dir,
                args.eval_time_budget,
                args.weed_count,
            )
            grouped_tasks[mode_name][algorithm] = []
            for seed in train_seeds:
                checkpoint = checkpoint_path(checkpoint_dir, algorithm, seed)
                validate_checkpoint(checkpoint, seed)
                output_path = per_seed_dir / f"{algorithm}_seed{seed}_eval.json"
                log_path = log_dir / f"{algorithm}_seed{seed}_eval.log"
                command = build_eval_command(
                    args.python,
                    algorithm,
                    config_path,
                    checkpoint,
                    args.device,
                    args.episodes,
                    eval_seeds_path,
                    output_path,
                )
                task = {
                    "mode": mode_name,
                    "algorithm": algorithm,
                    "seed": seed,
                    "checkpoint": str(checkpoint),
                    "output": str(output_path),
                    "log": str(log_path),
                    "config": str(config_path),
                    "command": command,
                }
                manifest_tasks.append(task)
                grouped_tasks[mode_name][algorithm].append(task)

    manifest = {
        "algorithms": algorithms,
        "spatial_modes": {
            mode: {
                **SPATIAL_MODES[mode],
                "time_budget": float(args.eval_time_budget),
                "num_weeds": int(args.weed_count),
                "num_weeds_min": int(args.weed_count),
                "num_weeds_max": int(args.weed_count),
                "cluster_radius": float(SPATIAL_MODES[mode].get("cluster_radius", DEFAULT_CLUSTER_RADIUS)),
            }
            for mode in modes
        },
        "training_seeds": train_seeds,
        "episodes": int(args.episodes),
        "eval_time_budget": float(args.eval_time_budget),
        "weed_count": int(args.weed_count),
        "device": args.device,
        "checkpoint_dir": str(checkpoint_dir),
        "output_dir": str(output_dir),
        "eval_seeds": str(eval_seeds_path),
        "dry_run": bool(args.dry_run),
        "tasks": manifest_tasks,
    }
    save_json(output_dir / "manifest.json", manifest)

    print(f"[eval_spatial_modes] output_dir: {output_dir}")
    print(f"[eval_spatial_modes] tasks: {len(manifest_tasks)}")
    for task in manifest_tasks:
        print("[eval_spatial_modes] task:", shlex.join(task["command"]))

    if args.dry_run:
        print("[eval_spatial_modes] dry-run only; no evaluate started")
        return 0

    for task in manifest_tasks:
        output_path = Path(task["output"])
        if args.skip_existing and output_path.is_file():
            print(
                f"[eval_spatial_modes] skipped existing {task['mode']} {task['algorithm']} seed{task['seed']}: {output_path}",
                flush=True,
            )
            continue
        print(f"[eval_spatial_modes] start {task['mode']} {task['algorithm']} seed{task['seed']}", flush=True)
        run_eval(task["command"], Path(task["log"]))
        print(f"[eval_spatial_modes] wrote {output_path}", flush=True)

    global_summary = {
        "algorithms": algorithms,
        "training_seeds": train_seeds,
        "episodes": int(args.episodes),
        "eval_time_budget": float(args.eval_time_budget),
        "weed_count": int(args.weed_count),
        "checkpoint_dir": str(checkpoint_dir),
        "output_dir": str(output_dir),
        "eval_seeds": str(eval_seeds_path),
        "modes": {},
    }

    for mode_name in modes:
        mode_payload = {
            "label": SPATIAL_MODES[mode_name]["label"],
            "env_overrides": manifest["spatial_modes"][mode_name],
            "algorithms": {},
        }
        for algorithm in algorithms:
            tasks = grouped_tasks[mode_name][algorithm]
            per_seed_metrics = {
                int(task["seed"]): load_metrics(Path(task["output"]))
                for task in tasks
            }
            aggregate = aggregate_metrics(per_seed_metrics)
            algorithm_dir = output_dir / mode_name / algorithm
            summary = {
                "mode": mode_name,
                "mode_label": SPATIAL_MODES[mode_name]["label"],
                "algorithm": algorithm,
                "training_seeds": train_seeds,
                "episodes": int(args.episodes),
                "eval_time_budget": float(args.eval_time_budget),
                "weed_count": int(args.weed_count),
                "env_overrides": manifest["spatial_modes"][mode_name],
                "per_seed": {
                    str(seed): {
                        "checkpoint": next(task["checkpoint"] for task in tasks if int(task["seed"]) == seed),
                        "output": next(task["output"] for task in tasks if int(task["seed"]) == seed),
                        "metrics": metrics,
                    }
                    for seed, metrics in per_seed_metrics.items()
                },
                "aggregate": aggregate,
            }
            save_json(algorithm_dir / "summary.json", summary)
            write_summary_md(
                algorithm_dir / "summary.md",
                f"Spatial mode summary: {mode_name} / {algorithm}",
                train_seeds,
                aggregate,
            )
            mode_payload["algorithms"][algorithm] = {
                "summary": str(algorithm_dir / "summary.json"),
                "aggregate": aggregate,
            }
            print(f"[eval_spatial_modes] summary: {algorithm_dir / 'summary.json'}")
        global_summary["modes"][mode_name] = mode_payload

    save_json(output_dir / "global_summary.json", global_summary)
    write_global_summary_md(output_dir / "global_summary.md", global_summary)
    print(f"[eval_spatial_modes] global summary: {output_dir / 'global_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
