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

from scripts.eval_multi_seed import (  # noqa: E402
    ALGO_SPECS,
    aggregate_metrics,
    checkpoint_path,
    load_metrics,
    parse_int_values,
    validate_checkpoint,
    write_eval_seeds,
)
from utils import ensure_dir, load_yaml, resolve_output_path, save_json  # noqa: E402


DEFAULT_TRAIN_SEEDS = [22, 33, 42, 123, 2026]
DEFAULT_ALGORITHMS = ["ppo", "ca_mppo"]
DISPLAY_NAME = {
    "ppo": "MLP-MPPO",
    "ca_mppo": "CA-MPPO",
}
THERMAL_SETTINGS = [
    ("cooler", 1.8, 1.65),
    ("nominal", 2.0, 1.50),
    ("hotter", 2.2, 1.35),
]
DEFAULT_EVAL_OVERRIDES = {
    "time_budget": 60.0,
    "sparse_ratio": 0.35,
    "cluster_ratio": 0.50,
    "band_ratio": 0.15,
}


def parse_thermal_settings(values: list[str] | None) -> list[tuple[str, float, float]]:
    if not values:
        return list(THERMAL_SETTINGS)
    settings: list[tuple[str, float, float]] = []
    seen: set[str] = set()
    for value in values:
        parts = [part.strip() for part in value.split(":")]
        if len(parts) != 3:
            raise SystemExit(
                "Thermal settings must be name:q_fire:q_cool, "
                f"got {value!r}"
            )
        name, q_fire, q_cool = parts[0], float(parts[1]), float(parts[2])
        if not name:
            raise SystemExit(f"Thermal setting name is empty in {value!r}")
        if name in seen:
            raise SystemExit(f"Duplicate thermal setting name: {name}")
        seen.add(name)
        settings.append((name, q_fire, q_cool))
    return settings


def write_eval_config(
    algorithm: str,
    output_dir: Path,
    setting_name: str,
    q_fire: float,
    q_cool: float,
    eval_time_budget: float,
    sparse_ratio: float,
    cluster_ratio: float,
    band_ratio: float,
) -> Path:
    base_config = load_yaml(ALGO_SPECS[algorithm])
    eval_config = copy.deepcopy(base_config)
    env_config = eval_config.setdefault("env_config", {})
    env_config.update({
        "time_budget": float(eval_time_budget),
        "sparse_ratio": float(sparse_ratio),
        "cluster_ratio": float(cluster_ratio),
        "band_ratio": float(band_ratio),
        "q_fire": float(q_fire),
        "q_cool": float(q_cool),
    })

    config_dir = ensure_dir(output_dir / "_configs" / setting_name)
    out_path = config_dir / f"{algorithm}_{setting_name}_qfire{q_fire:g}_qcool{q_cool:g}.yaml"
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(eval_config, f, sort_keys=False, allow_unicode=True)
    return out_path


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


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values))


def sample_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = mean(values)
    return float(math.sqrt(sum((value - mu) ** 2 for value in values) / (len(values) - 1)))


def aggregate_differences(
    ca_metrics_by_seed: dict[int, dict[str, float]],
    mlp_metrics_by_seed: dict[int, dict[str, float]],
) -> dict[str, dict[str, Any]]:
    paired_keys = sorted(set(ca_metrics_by_seed[next(iter(ca_metrics_by_seed))]) & set(mlp_metrics_by_seed[next(iter(mlp_metrics_by_seed))]))
    out: dict[str, dict[str, Any]] = {}
    for key in paired_keys:
        values_by_seed: dict[str, float] = {}
        for seed in sorted(set(ca_metrics_by_seed) & set(mlp_metrics_by_seed)):
            if key in ca_metrics_by_seed[seed] and key in mlp_metrics_by_seed[seed]:
                values_by_seed[str(seed)] = ca_metrics_by_seed[seed][key] - mlp_metrics_by_seed[seed][key]
        values = list(values_by_seed.values())
        if values:
            out[key] = {
                "mean": mean(values),
                "std": sample_std(values),
                "values_by_seed": values_by_seed,
            }
    return out


def metric_mean(summary: dict[str, Any], metric: str) -> float:
    return float(summary["aggregate"][metric]["mean"])


def diff_mean(summary: dict[str, Any], metric: str) -> float:
    return float(summary["paired_differences"][metric]["mean"])


def write_summary_md(path: Path, summary: dict[str, Any]) -> None:
    def mean_std(metric: dict[str, Any], scale: float = 1.0) -> str:
        return f"{metric['mean'] * scale:.2f}±{metric['std'] * scale:.2f}"

    lines = [
        "# Thermal sensitivity evaluation",
        "",
        "Evaluation-time perturbation only; trained checkpoints are unchanged.",
        "",
        "| Setting | q_fire | q_cool | CA W-Hit (%) | MLP W-Hit (%) | Δ W-Hit (pp) | CA Max Temp (°C) | MLP Max Temp (°C) | Δ Max Temp (°C) | CA Margin (°C) | MLP Margin (°C) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for setting in summary["settings"]:
        name = setting["name"]
        algos = setting["algorithms"]
        diff = setting["paired_differences"]
        ca = algos["ca_mppo"]["aggregate"]
        mlp = algos["ppo"]["aggregate"]
        ca_w_hit = mean_std(ca["avg_w_hit"], 100.0)
        mlp_w_hit = mean_std(mlp["avg_w_hit"], 100.0)
        diff_w_hit = diff["avg_w_hit"]["mean"] * 100.0
        ca_max = mean_std(ca["avg_max_temp"])
        mlp_max = mean_std(mlp["avg_max_temp"])
        diff_max = diff["avg_max_temp"]["mean"]
        ca_margin = 60.0 - ca["avg_max_temp"]["mean"]
        mlp_margin = 60.0 - mlp["avg_max_temp"]["mean"]
        ca_margin_text = f"{ca_margin:.2f}±{ca['avg_max_temp']['std']:.2f}"
        mlp_margin_text = f"{mlp_margin:.2f}±{mlp['avg_max_temp']['std']:.2f}"
        lines.append(
            f"| {name} | {setting['q_fire']:.2f} | {setting['q_cool']:.2f} "
            f"| {ca_w_hit} | {mlp_w_hit} | {diff_w_hit:+.2f} "
            f"| {ca_max} | {mlp_max} | {diff_max:+.2f} "
            f"| {ca_margin_text} | {mlp_margin_text} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluation-time thermal sensitivity check for CA-MPPO vs MLP-MPPO"
    )
    parser.add_argument("--algorithms", nargs="*", default=DEFAULT_ALGORITHMS)
    parser.add_argument("--seeds", nargs="*", default=None)
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints" / "multi_seed_res"), type=str)
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "thermal_sensitivity_light"), type=str)
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--episodes", default=200, type=int)
    parser.add_argument("--eval-time-budget", default=DEFAULT_EVAL_OVERRIDES["time_budget"], type=float)
    parser.add_argument("--sparse-ratio", default=DEFAULT_EVAL_OVERRIDES["sparse_ratio"], type=float)
    parser.add_argument("--cluster-ratio", default=DEFAULT_EVAL_OVERRIDES["cluster_ratio"], type=float)
    parser.add_argument("--band-ratio", default=DEFAULT_EVAL_OVERRIDES["band_ratio"], type=float)
    parser.add_argument("--setting", action="append", default=None, help="name:q_fire:q_cool; may be repeated")
    parser.add_argument("--eval-seeds", default=None, type=str)
    parser.add_argument("--python", default=sys.executable, type=str)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    algorithms = list(args.algorithms)
    unknown = sorted(set(algorithms) - set(ALGO_SPECS))
    if unknown:
        raise SystemExit(f"Unknown algorithms: {unknown}")
    if "ppo" not in algorithms or "ca_mppo" not in algorithms:
        raise SystemExit("This lightweight script expects both --algorithms ppo ca_mppo")

    train_seeds = parse_int_values(args.seeds, DEFAULT_TRAIN_SEEDS)
    checkpoint_dir = resolve_output_path(args.checkpoint_dir)
    output_dir = ensure_dir(resolve_output_path(args.output_dir))
    thermal_settings = parse_thermal_settings(args.setting)

    ratio_sum = float(args.sparse_ratio) + float(args.cluster_ratio) + float(args.band_ratio)
    if abs(ratio_sum - 1.0) > 1e-9:
        raise SystemExit(
            "Eval distribution ratios must sum to 1.0: "
            f"sparse={args.sparse_ratio}, cluster={args.cluster_ratio}, band={args.band_ratio}"
        )

    eval_seeds_path = resolve_output_path(args.eval_seeds) if args.eval_seeds else output_dir / f"eval_seeds_{args.episodes}.json"
    eval_seeds_path = write_eval_seeds(eval_seeds_path, args.episodes)

    tasks: list[dict[str, Any]] = []
    for setting_name, q_fire, q_cool in thermal_settings:
        for algorithm in algorithms:
            config_path = write_eval_config(
                algorithm,
                output_dir,
                setting_name,
                q_fire,
                q_cool,
                args.eval_time_budget,
                args.sparse_ratio,
                args.cluster_ratio,
                args.band_ratio,
            )
            for seed in train_seeds:
                checkpoint = checkpoint_path(checkpoint_dir, algorithm, seed)
                validate_checkpoint(checkpoint, seed)
                output_path = output_dir / "per_seed" / setting_name / f"{algorithm}_seed{seed}_eval.json"
                log_path = output_dir / "_logs" / setting_name / f"{algorithm}_seed{seed}_eval.log"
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
                tasks.append({
                    "setting": setting_name,
                    "q_fire": q_fire,
                    "q_cool": q_cool,
                    "algorithm": algorithm,
                    "display_name": DISPLAY_NAME.get(algorithm, algorithm),
                    "seed": seed,
                    "checkpoint": str(checkpoint),
                    "config": str(config_path),
                    "output": str(output_path),
                    "log": str(log_path),
                    "command": command,
                })

    manifest = {
        "purpose": "evaluation-time thermal sensitivity",
        "training_seeds": train_seeds,
        "algorithms": algorithms,
        "display_names": DISPLAY_NAME,
        "settings": [
            {"name": name, "q_fire": q_fire, "q_cool": q_cool}
            for name, q_fire, q_cool in thermal_settings
        ],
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
        "eval_seeds": str(eval_seeds_path),
        "dry_run": bool(args.dry_run),
        "tasks": tasks,
    }
    save_json(output_dir / "manifest.json", manifest)

    print(f"[thermal_sensitivity] output_dir: {output_dir}")
    for task in tasks:
        print("[thermal_sensitivity] task:", shlex.join(task["command"]))

    if args.dry_run:
        print("[thermal_sensitivity] dry-run only; no evaluate started")
        return 0

    for task in tasks:
        output_path = Path(task["output"])
        if args.skip_existing and output_path.is_file():
            print(
                f"[thermal_sensitivity] skipped {task['setting']} "
                f"{task['algorithm']} seed{task['seed']}: {output_path}",
                flush=True,
            )
            continue
        print(
            f"[thermal_sensitivity] start {task['setting']} "
            f"{task['algorithm']} seed{task['seed']}",
            flush=True,
        )
        run_eval(task["command"], Path(task["log"]))
        print(f"[thermal_sensitivity] wrote {output_path}", flush=True)

    settings_summary: list[dict[str, Any]] = []
    for setting_name, q_fire, q_cool in thermal_settings:
        setting_tasks = [task for task in tasks if task["setting"] == setting_name]
        algorithms_summary: dict[str, Any] = {}
        per_seed_metrics_by_algorithm: dict[str, dict[int, dict[str, float]]] = {}
        for algorithm in algorithms:
            algo_tasks = [task for task in setting_tasks if task["algorithm"] == algorithm]
            per_seed_metrics = {
                int(task["seed"]): load_metrics(Path(task["output"]))
                for task in algo_tasks
            }
            per_seed_metrics_by_algorithm[algorithm] = per_seed_metrics
            algorithms_summary[algorithm] = {
                "display_name": DISPLAY_NAME.get(algorithm, algorithm),
                "per_seed": {
                    str(seed): metrics
                    for seed, metrics in per_seed_metrics.items()
                },
                "aggregate": aggregate_metrics(per_seed_metrics),
            }
        paired_differences = aggregate_differences(
            per_seed_metrics_by_algorithm["ca_mppo"],
            per_seed_metrics_by_algorithm["ppo"],
        )
        settings_summary.append({
            "name": setting_name,
            "q_fire": q_fire,
            "q_cool": q_cool,
            "algorithms": algorithms_summary,
            "paired_differences": paired_differences,
        })

    summary = {
        "purpose": "evaluation-time thermal sensitivity",
        "training_seeds": train_seeds,
        "algorithms": algorithms,
        "display_names": DISPLAY_NAME,
        "eval_env_overrides": {
            "time_budget": float(args.eval_time_budget),
            "sparse_ratio": float(args.sparse_ratio),
            "cluster_ratio": float(args.cluster_ratio),
            "band_ratio": float(args.band_ratio),
        },
        "episodes": int(args.episodes),
        "settings": settings_summary,
    }
    save_json(output_dir / "summary.json", summary)
    write_summary_md(output_dir / "summary.md", summary)
    print(f"[thermal_sensitivity] summary: {output_dir / 'summary.json'}")
    print(f"[thermal_sensitivity] table: {output_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
