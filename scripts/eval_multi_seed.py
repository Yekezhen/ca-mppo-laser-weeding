# 单算法多 seed 评估脚本使用说明
#
# 用途：
#   对同一个算法的多个训练 seed checkpoint 逐个调用 eval/evaluate.py，
#   然后把每个 seed 的 metrics 汇总成均值和标准差。这个脚本只做评估编排，
#   不改 eval/evaluate.py 的指标逻辑，也不改原始训练配置。
#
# 重要行为：
#   - 一次只评估一个算法：dqn、a2c、ppo 或 ca_mppo。
#   - 默认训练 seed 是 22、33、42、123、2026。
#   - 评估环境默认覆盖 env_config.time_budget=60.0。
#   - 评估环境默认覆盖合成分布比例：sparse_ratio=0.5、cluster_ratio=0.4、band_ratio=0.1；
#     可用 --sparse-ratio / --cluster-ratio / --band-ratio 覆盖。
#   - 每个训练 seed 使用同一份 eval seeds JSON，保证评估环境序列一致。
#   - 每个 checkpoint 评估前会读取元数据，校验 training.seed 是否和文件名 seed 一致。
#   - 如果 checkpoint 缺失或 seed 元数据不匹配，脚本会直接报错，不会静默跳过。
#
# 常用命令：
#   1) 评估 DQN 三个 seed，并输出均值/标准差：
#      python scripts/eval_multi_seed.py \
#        --algorithm dqn \
#        --seeds 22 33 42 123 2026 \
#        --checkpoint-dir checkpoints/multi_seed_res \
#        --output-dir results/multi_seed_eval/dqn \
#        --device cuda \
#        --episodes 200 \
#        --python python
#
#   2) 只评估部分训练 seed：
#      python scripts/eval_multi_seed.py \
#        --algorithm a2c \
#        --seeds 42 2026 \
#        --checkpoint-dir checkpoints/multi_seed_res \
#        --output-dir results/multi_seed_eval/a2c_partial \
#        --device cuda \
#        --episodes 200 \
#        --python python
#
#   3) dry-run：只生成配置、eval seeds、manifest，并打印命令，不启动评估：
#      python scripts/eval_multi_seed.py \
#        --algorithm dqn \
#        --checkpoint-dir checkpoints/multi_seed_res \
#        --output-dir .test_outputs/eval_multi_seed_dqn_dry_run \
#        --device cpu \
#        --episodes 3 \
#        --dry-run \
#        --python python
#
# 输出目录结构：
#   <output-dir>/
#     _configs/<algo>_eval_time60.yaml      time_budget=60.0 的评估配置
#     _logs/<algo>_seed*_eval.log           每个 seed 的 evaluate 子进程日志
#     eval_seeds_<episodes>.json            所有训练 seed 共用的评估 episode seeds
#     manifest.json                         任务清单和实际命令
#     per_seed/<algo>_seed*_eval.json       每个训练 seed 的原始评估结果
#     summary.json                          每个指标的 mean/std/values_by_seed
#     summary.md                            方便查看的 Markdown 表格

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


DEFAULT_TRAIN_SEEDS = [22, 33, 42, 123, 2026]
DEFAULT_EVAL_TIME_BUDGET = 60.0
DEFAULT_EVAL_ENV_OVERRIDES = {
    "time_budget": DEFAULT_EVAL_TIME_BUDGET,
    "sparse_ratio": 0.5,
    "cluster_ratio": 0.4,
    "band_ratio": 0.1,
}

ALGO_SPECS = {
    "dqn": ROOT / "configs" / "dqn_seed22_3m.yaml",
    "a2c": ROOT / "configs" / "a2c_seed22_3m.yaml",
    "ppo": ROOT / "configs" / "ppo_seed22_3m.yaml",
    "ca_mppo": ROOT / "configs" / "ca_mppo_seed22_3m.yaml",
    "set_attn_mppo": ROOT / "configs" / "set_attn_mppo.yaml",
}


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
    output_dir: Path,
    eval_time_budget: float,
    sparse_ratio: float,
    cluster_ratio: float,
    band_ratio: float,
) -> Path:
    base_config_path = ALGO_SPECS[algorithm]
    base_config = load_yaml(base_config_path)
    eval_config = copy.deepcopy(base_config)
    env_config = eval_config.setdefault("env_config", {})
    env_config.update({
        "time_budget": float(eval_time_budget),
        "sparse_ratio": float(sparse_ratio),
        "cluster_ratio": float(cluster_ratio),
        "band_ratio": float(band_ratio),
    })

    config_dir = ensure_dir(output_dir / "_configs")
    out_path = config_dir / f"{algorithm}_eval_time{eval_time_budget:g}.yaml"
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


def write_summary_md(path: Path, algorithm: str, train_seeds: list[int], aggregate: dict[str, dict[str, Any]]) -> None:
    lines = [
        f"# Multi-seed evaluation summary: {algorithm}",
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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate one algorithm across multiple training seeds")
    parser.add_argument("--algorithm", required=True, choices=sorted(ALGO_SPECS))
    parser.add_argument("--seeds", nargs="*", default=None, help="Training seeds, e.g. --seeds 22 33 42 123 2026")
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints" / "multi_seed_res"), type=str)
    parser.add_argument("--output-dir", default=None, type=str)
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--episodes", default=200, type=int)
    parser.add_argument("--eval-time-budget", default=DEFAULT_EVAL_TIME_BUDGET, type=float)
    parser.add_argument("--sparse-ratio", default=DEFAULT_EVAL_ENV_OVERRIDES["sparse_ratio"], type=float)
    parser.add_argument("--cluster-ratio", default=DEFAULT_EVAL_ENV_OVERRIDES["cluster_ratio"], type=float)
    parser.add_argument("--band-ratio", default=DEFAULT_EVAL_ENV_OVERRIDES["band_ratio"], type=float)
    parser.add_argument("--eval-seeds", default=None, type=str, help="Optional eval seed JSON; generated under output-dir when omitted")
    parser.add_argument("--python", default=sys.executable, type=str)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    train_seeds = parse_int_values(args.seeds, DEFAULT_TRAIN_SEEDS)
    checkpoint_dir = resolve_output_path(args.checkpoint_dir)
    output_dir = ensure_dir(resolve_output_path(args.output_dir) if args.output_dir else ROOT / "results" / "multi_seed_eval" / args.algorithm)
    per_seed_dir = ensure_dir(output_dir / "per_seed")
    log_dir = ensure_dir(output_dir / "_logs")

    ratio_sum = float(args.sparse_ratio) + float(args.cluster_ratio) + float(args.band_ratio)
    if abs(ratio_sum - 1.0) > 1e-9:
        raise SystemExit(
            "Eval distribution ratios must sum to 1.0: "
            f"sparse={args.sparse_ratio}, cluster={args.cluster_ratio}, band={args.band_ratio}"
        )

    config_path = write_eval_config(
        args.algorithm,
        output_dir,
        args.eval_time_budget,
        args.sparse_ratio,
        args.cluster_ratio,
        args.band_ratio,
    )
    eval_seeds_path = resolve_output_path(args.eval_seeds) if args.eval_seeds else output_dir / f"eval_seeds_{args.episodes}.json"
    eval_seeds_path = write_eval_seeds(eval_seeds_path, args.episodes)

    tasks: list[dict[str, Any]] = []
    for seed in train_seeds:
        checkpoint = checkpoint_path(checkpoint_dir, args.algorithm, seed)
        validate_checkpoint(checkpoint, seed)
        output_path = per_seed_dir / f"{args.algorithm}_seed{seed}_eval.json"
        log_path = log_dir / f"{args.algorithm}_seed{seed}_eval.log"
        command = build_eval_command(
            args.python,
            args.algorithm,
            config_path,
            checkpoint,
            args.device,
            args.episodes,
            eval_seeds_path,
            output_path,
        )
        tasks.append({
            "seed": seed,
            "checkpoint": str(checkpoint),
            "output": str(output_path),
            "log": str(log_path),
            "command": command,
        })

    manifest = {
        "algorithm": args.algorithm,
        "training_seeds": train_seeds,
        "eval_time_budget": float(args.eval_time_budget),
        "eval_env_overrides": {
            "time_budget": float(args.eval_time_budget),
            "sparse_ratio": float(args.sparse_ratio),
            "cluster_ratio": float(args.cluster_ratio),
            "band_ratio": float(args.band_ratio),
        },
        "episodes": int(args.episodes),
        "device": args.device,
        "checkpoint_dir": str(checkpoint_dir),
        "output_dir": str(output_dir),
        "eval_config": str(config_path),
        "eval_seeds": str(eval_seeds_path),
        "dry_run": bool(args.dry_run),
        "tasks": tasks,
    }
    save_json(output_dir / "manifest.json", manifest)

    print(f"[eval_multi_seed] output_dir: {output_dir}")
    for task in tasks:
        print("[eval_multi_seed] task:", shlex.join(task["command"]))

    if args.dry_run:
        print("[eval_multi_seed] dry-run only; no evaluate started")
        return 0

    for task in tasks:
        output_path = Path(task["output"])
        if args.skip_existing and output_path.is_file():
            print(f"[eval_multi_seed] skipped existing seed{task['seed']}: {output_path}", flush=True)
            continue
        print(f"[eval_multi_seed] start seed{task['seed']}", flush=True)
        run_eval(task["command"], Path(task["log"]))
        print(f"[eval_multi_seed] wrote {output_path}", flush=True)

    per_seed_metrics = {
        int(task["seed"]): load_metrics(Path(task["output"]))
        for task in tasks
    }
    aggregate = aggregate_metrics(per_seed_metrics)
    summary = {
        "algorithm": args.algorithm,
        "training_seeds": train_seeds,
        "eval_time_budget": float(args.eval_time_budget),
        "eval_env_overrides": {
            "time_budget": float(args.eval_time_budget),
            "sparse_ratio": float(args.sparse_ratio),
            "cluster_ratio": float(args.cluster_ratio),
            "band_ratio": float(args.band_ratio),
        },
        "episodes": int(args.episodes),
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
    save_json(output_dir / "summary.json", summary)
    write_summary_md(output_dir / "summary.md", args.algorithm, train_seeds, aggregate)
    print(f"[eval_multi_seed] summary: {output_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
