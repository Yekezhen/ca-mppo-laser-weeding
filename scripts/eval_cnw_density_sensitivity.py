# 合成环境杂草数量敏感性评估脚本使用说明
#
# 用途：
#   使用 checkpoints/multi_seed_res 中已经训练好的四个算法 checkpoint，
#   在合成环境里按杂草数量区间构造 low / medium / high 三个密度等级，
#   然后对多个训练 seed 的结果取均值和样本标准差。这个脚本只做 evaluate
#   编排和结果汇总，不改 eval/evaluate.py 的评估逻辑，也不改训练 checkpoint。
#
# 评估口径：
#   - 数据源           : synthetic EnvConfig，不使用 CropAndWeed
#   - density levels   : low=10~30, medium=30~50, high=50~80 株杂草
#   - spatial mix      : sparse/cluster/band = 0.35/0.50/0.15
#   - algorithms       : dqn, a2c, ppo, ca_mppo
#   - training seeds   : 默认 22, 33, 42, 123, 2026
#   - checkpoint dir   : checkpoints/multi_seed_res
#   - eval episodes    : 默认每个训练 seed 评估 200 episodes
#   - eval time_budget : 60s
#
# 正式运行：
#   python scripts/eval_cnw_density_sensitivity.py \
#     --algorithms dqn a2c ppo ca_mppo \
#     --densities low medium high \
#     --seeds 22 33 42 123 2026 \
#     --checkpoint-dir checkpoints/multi_seed_res \
#     --output-dir results/weed_count_sensitivity_synth_time60_200eps_5seeds \
#     --device cuda \
#     --episodes 200 \
#     --eval-time-budget 60 \
#     --python python
#
# dry-run 检查任务矩阵和派生配置，不启动 evaluate：
#   python scripts/eval_cnw_density_sensitivity.py \
#     --dry-run \
#     --device cpu \
#     --episodes 2 \
#     --seeds 22 \
#     --algorithms ppo \
#     --densities low \
#     --output-dir .test_outputs/eval_weed_count_sensitivity_dry_run \
#     --python python
#
# 输出结构：
#   results/weed_count_sensitivity_synth_time60_200eps_5seeds/
#   ├── eval_seeds_200.json
#   ├── manifest.json
#   ├── global_summary.json
#   ├── global_summary.md
#   ├── low/<algorithm>/summary.json 和 summary.md
#   ├── medium/<algorithm>/summary.json 和 summary.md
#   └── high/<algorithm>/summary.json 和 summary.md
#
# 每个 <density>/<algorithm>/summary.json 会保存该算法在该杂草数量区间下各训练 seed 的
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
DEFAULT_DENSITIES = ["low", "medium", "high"]
DEFAULT_TRAIN_SEEDS = [22, 33, 42, 123, 2026]
DEFAULT_EPISODES = 200
DEFAULT_EVAL_TIME_BUDGET = 60.0
DEFAULT_SPARSE_RATIO = 0.35
DEFAULT_CLUSTER_RATIO = 0.50
DEFAULT_BAND_RATIO = 0.15

DENSITY_SPECS = {
    "low": (10, 30),
    "medium": (30, 50),
    "high": (50, 80),
}

ALGO_SPECS = {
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


def write_eval_config(
    algorithm: str,
    density: str,
    algorithm_dir: Path,
    eval_time_budget: float,
    sparse_ratio: float,
    cluster_ratio: float,
    band_ratio: float,
) -> Path:
    low, high = DENSITY_SPECS[density]
    base_config = load_yaml(ALGO_SPECS[algorithm])
    eval_config = copy.deepcopy(base_config)
    env_config = eval_config.setdefault("env_config", {})
    env_config.update({
        "cnw_session": "",
        "cnw_bbox_dir": "",
        "time_budget": float(eval_time_budget),
        "num_weeds": int(round((low + high) / 2)),
        "num_weeds_min": int(low),
        "num_weeds_max": int(high),
        "sparse_ratio": float(sparse_ratio),
        "cluster_ratio": float(cluster_ratio),
        "band_ratio": float(band_ratio),
    })

    config_dir = ensure_dir(algorithm_dir / "_configs")
    out_path = config_dir / f"{algorithm}_eval_synth_{density}_weeds{low}-{high}_time{eval_time_budget:g}.yaml"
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


def load_eval_metrics(path: Path) -> tuple[dict[str, float], dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        raise SystemExit(f"Missing metrics in eval output: {path}")
    numeric_metrics = {
        key: float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    return numeric_metrics, payload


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


def write_summary_md(
    path: Path,
    title: str,
    train_seeds: list[int],
    aggregate: dict[str, dict[str, Any]],
) -> None:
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
    spatial = global_summary["spatial_ratios"]
    lines = [
        "# Synthetic weed-count density sensitivity summary",
        "",
        f"Episodes per seed: {global_summary['episodes']}",
        f"Training seeds: {', '.join(str(seed) for seed in global_summary['training_seeds'])}",
        f"Eval time budget: {global_summary['eval_time_budget']} s",
        f"Spatial mix: sparse={spatial['sparse']}, cluster={spatial['cluster']}, band={spatial['band']}",
        "",
    ]
    header = ["density", "weed_count", "algorithm", "episodes/seed", *GLOBAL_METRICS]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for density, density_payload in global_summary["densities"].items():
        low, high = density_payload["weed_count_range"]
        weed_count = f"{low}-{high}"
        for algorithm, algo_payload in density_payload["algorithms"].items():
            aggregate = algo_payload["aggregate"]
            row = [
                density,
                weed_count,
                algorithm,
                str(algo_payload.get("num_episodes", "n/a")),
                *[metric_pair(aggregate, metric) for metric in GLOBAL_METRICS],
            ]
            lines.append("| " + " | ".join(row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate algorithms across synthetic weed-count density levels")
    parser.add_argument("--algorithms", nargs="*", default=None, help="Algorithms, e.g. --algorithms dqn ppo or dqn,ppo")
    parser.add_argument("--densities", nargs="*", default=None, help="Density levels: low, medium, high")
    parser.add_argument("--seeds", nargs="*", default=None, help="Training seeds, e.g. --seeds 22 33 42 123 2026")
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints" / "multi_seed_res"), type=str)
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "weed_count_sensitivity_synth_time60_200eps_5seeds"), type=str)
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--episodes", default=DEFAULT_EPISODES, type=int, help="Synthetic eval episodes per training seed")
    parser.add_argument("--episodes-per-session", default=None, type=int, help="Deprecated alias for --episodes")
    parser.add_argument("--eval-time-budget", default=DEFAULT_EVAL_TIME_BUDGET, type=float)
    parser.add_argument("--sparse-ratio", default=DEFAULT_SPARSE_RATIO, type=float)
    parser.add_argument("--cluster-ratio", default=DEFAULT_CLUSTER_RATIO, type=float)
    parser.add_argument("--band-ratio", default=DEFAULT_BAND_RATIO, type=float)
    parser.add_argument("--eval-seeds", default=None, type=str, help="Optional eval seed JSON; generated under output-dir when omitted")
    parser.add_argument("--python", default=sys.executable, type=str)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    algorithms = parse_choice_values(args.algorithms, DEFAULT_ALGORITHMS, set(ALGO_SPECS), "algorithm")
    densities = parse_choice_values(args.densities, DEFAULT_DENSITIES, set(DEFAULT_DENSITIES), "density")
    train_seeds = parse_int_values(args.seeds, DEFAULT_TRAIN_SEEDS)
    episodes = int(args.episodes_per_session) if args.episodes_per_session is not None else int(args.episodes)

    if episodes <= 0:
        raise SystemExit(f"--episodes must be positive, got {episodes}")

    ratio_sum = float(args.sparse_ratio) + float(args.cluster_ratio) + float(args.band_ratio)
    if not math.isclose(ratio_sum, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise SystemExit(
            "--sparse-ratio + --cluster-ratio + --band-ratio must equal 1.0, "
            f"got {ratio_sum}"
        )

    checkpoint_dir = resolve_output_path(args.checkpoint_dir)
    output_dir = ensure_dir(resolve_output_path(args.output_dir))
    eval_seeds_path = resolve_output_path(args.eval_seeds) if args.eval_seeds else output_dir / f"eval_seeds_{episodes}.json"
    eval_seeds_path = write_eval_seeds(eval_seeds_path, episodes)

    manifest_tasks: list[dict[str, Any]] = []
    grouped_tasks: dict[str, dict[str, list[dict[str, Any]]]] = {density: {} for density in densities}

    for density in densities:
        low, high = DENSITY_SPECS[density]
        for algorithm in algorithms:
            algorithm_dir = ensure_dir(output_dir / density / algorithm)
            per_seed_dir = ensure_dir(algorithm_dir / "per_seed")
            log_dir = ensure_dir(algorithm_dir / "_logs")
            config_path = write_eval_config(
                algorithm,
                density,
                algorithm_dir,
                args.eval_time_budget,
                args.sparse_ratio,
                args.cluster_ratio,
                args.band_ratio,
            )
            grouped_tasks[density][algorithm] = []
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
                    episodes,
                    eval_seeds_path,
                    output_path,
                )
                task = {
                    "density": density,
                    "weed_count_range": [low, high],
                    "algorithm": algorithm,
                    "seed": seed,
                    "checkpoint": str(checkpoint),
                    "output": str(output_path),
                    "log": str(log_path),
                    "config": str(config_path),
                    "command": command,
                }
                manifest_tasks.append(task)
                grouped_tasks[density][algorithm].append(task)

    manifest = {
        "algorithms": algorithms,
        "densities": densities,
        "density_ranges": {density: list(DENSITY_SPECS[density]) for density in densities},
        "spatial_ratios": {
            "sparse": float(args.sparse_ratio),
            "cluster": float(args.cluster_ratio),
            "band": float(args.band_ratio),
        },
        "training_seeds": train_seeds,
        "episodes": episodes,
        "eval_time_budget": float(args.eval_time_budget),
        "device": args.device,
        "checkpoint_dir": str(checkpoint_dir),
        "output_dir": str(output_dir),
        "eval_seeds": str(eval_seeds_path),
        "dry_run": bool(args.dry_run),
        "tasks": manifest_tasks,
    }
    save_json(output_dir / "manifest.json", manifest)

    print(f"[eval_weed_count_density] output_dir: {output_dir}")
    print(f"[eval_weed_count_density] tasks: {len(manifest_tasks)}")
    for task in manifest_tasks:
        print("[eval_weed_count_density] task:", shlex.join(task["command"]))

    if args.dry_run:
        print("[eval_weed_count_density] dry-run only; no evaluate started")
        return 0

    for task in manifest_tasks:
        output_path = Path(task["output"])
        if args.skip_existing and output_path.is_file():
            print(
                f"[eval_weed_count_density] skipped existing {task['density']} {task['algorithm']} seed{task['seed']}: {output_path}",
                flush=True,
            )
            continue
        print(f"[eval_weed_count_density] start {task['density']} {task['algorithm']} seed{task['seed']}", flush=True)
        run_eval(task["command"], Path(task["log"]))
        print(f"[eval_weed_count_density] wrote {output_path}", flush=True)

    global_summary = {
        "algorithms": algorithms,
        "density_levels": densities,
        "density_ranges": {density: list(DENSITY_SPECS[density]) for density in densities},
        "spatial_ratios": {
            "sparse": float(args.sparse_ratio),
            "cluster": float(args.cluster_ratio),
            "band": float(args.band_ratio),
        },
        "training_seeds": train_seeds,
        "episodes": episodes,
        "eval_time_budget": float(args.eval_time_budget),
        "checkpoint_dir": str(checkpoint_dir),
        "output_dir": str(output_dir),
        "eval_seeds": str(eval_seeds_path),
        "densities": {},
    }

    for density in densities:
        low, high = DENSITY_SPECS[density]
        density_payload = {
            "weed_count_range": [low, high],
            "algorithms": {},
        }
        for algorithm in algorithms:
            tasks = grouped_tasks[density][algorithm]
            per_seed_metrics: dict[int, dict[str, float]] = {}
            per_seed_payloads: dict[int, dict[str, Any]] = {}
            for task in tasks:
                metrics, eval_payload = load_eval_metrics(Path(task["output"]))
                seed = int(task["seed"])
                per_seed_metrics[seed] = metrics
                per_seed_payloads[seed] = eval_payload

            aggregate = aggregate_metrics(per_seed_metrics)
            algorithm_dir = output_dir / density / algorithm
            first_payload = next(iter(per_seed_payloads.values()), {})
            num_episodes = int(first_payload.get("num_episodes", len(first_payload.get("per_episode", []))))
            summary = {
                "density": density,
                "weed_count_range": [low, high],
                "algorithm": algorithm,
                "training_seeds": train_seeds,
                "episodes": episodes,
                "eval_time_budget": float(args.eval_time_budget),
                "spatial_ratios": global_summary["spatial_ratios"],
                "num_episodes_per_seed": num_episodes,
                "per_seed": {
                    str(seed): {
                        "checkpoint": next(task["checkpoint"] for task in tasks if int(task["seed"]) == seed),
                        "output": next(task["output"] for task in tasks if int(task["seed"]) == seed),
                        "num_episodes": int(per_seed_payloads[seed].get("num_episodes", len(per_seed_payloads[seed].get("per_episode", [])))),
                        "metrics": metrics,
                    }
                    for seed, metrics in per_seed_metrics.items()
                },
                "aggregate": aggregate,
            }
            save_json(algorithm_dir / "summary.json", summary)
            write_summary_md(
                algorithm_dir / "summary.md",
                f"Synthetic weed-count density summary: {density} / {algorithm}",
                train_seeds,
                aggregate,
            )
            density_payload["algorithms"][algorithm] = {
                "summary": str(algorithm_dir / "summary.json"),
                "num_episodes": num_episodes,
                "aggregate": aggregate,
            }
            print(f"[eval_weed_count_density] summary: {algorithm_dir / 'summary.json'}")
        global_summary["densities"][density] = density_payload

    save_json(output_dir / "global_summary.json", global_summary)
    write_global_summary_md(output_dir / "global_summary.md", global_summary)
    print(f"[eval_weed_count_density] global summary: {output_dir / 'global_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
