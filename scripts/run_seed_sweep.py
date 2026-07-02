# Seed sweep 批量训练脚本使用说明
#
# 用途：
#   这个脚本用来补跑多训练 seed 的主实验，默认覆盖四条主算法：
#   dqn、a2c、ppo、ca_mppo。脚本不会改四个训练入口本身，而是先从 seed22
#   的 3m 模板配置生成每个 seed 对应的 YAML，再用 subprocess 串行调用现有的
#   algos/train_*.py。
#
# 重要行为：
#   - 默认任务矩阵是 4 个 seed x 4 个算法，一共 16 个训练任务。
#   - 生成配置会把 training.seed 改成目标 seed。
#   - 生成配置会把 env_config.time_budget 改成 50.0。
#   - 除 seed 和 time_budget 外，其他字段都继承当前 *_seed22_3m.yaml 模板。
#   - 脚本只负责训练，不会在训练结束后自动调用 eval/evaluate.py。
#   - 训练任务按顺序串行执行，避免单 GPU 同时跑多个任务导致显存不够。
#
# 常用命令：
#   1) 新建一个完整 seed sweep，输出到默认 timestamp 目录：
#      python scripts/run_seed_sweep.py \
#        --device cuda \
#        --python python
#
#   2) 新建一个完整 seed sweep，并指定输出目录：
#      python scripts/run_seed_sweep.py \
#        --device cuda \
#        --output-root checkpoints/seed_sweep_3m \
#        --python python
#
#   3) 从已有批次目录断点续跑：
#      python scripts/run_seed_sweep.py \
#        --resume-root checkpoints/seed_sweep_3m \
#        --device cuda \
#        --python python
#
#   4) 只做 dry-run：生成配置、manifest 和 status，但不启动训练：
#      python scripts/run_seed_sweep.py \
#        --device cpu \
#        --dry-run \
#        --output-root .test_outputs/seed_sweep_dry_run \
#        --python python
#
# 常用参数：
#   --seeds 33 42 123 2026
#      指定要跑的 seed。也支持逗号写法，例如 --seeds 33,42,123,2026。
#
#   --algorithms dqn a2c ppo ca_mppo
#      指定要跑的算法。也支持逗号写法，例如 --algorithms dqn,ppo。
#
#   --device cuda
#      传给每个训练脚本的设备参数。dry-run 或轻量检查时可以用 cpu。
#
#   --output-root PATH
#      新建批次并输出到 PATH。不能和 --resume-root 同时使用。
#
#   --resume-root PATH
#      复用一个已有批次目录。脚本只会跳过 checkpoint 元数据匹配当前要求的已完成任务，
#      校验项包括算法、seed 和 time_budget=50.0。旧的 time_budget=60.0 结果会被视为
#      stale run，不会跳过，会重新训练。
#
#   --continue-on-error
#      某个任务失败后继续跑后面的任务。只要有任意任务失败，最终退出码仍然是非 0。
#
#   --skip-completed
#      在非 resume 模式下，也检查 output-root 下已有的匹配完成任务并跳过。
#
# 输出目录结构：
#   <output-root>/
#     _configs/                       每个 seed/algo 生成的一份 YAML
#     _logs/                          每个 seed/algo 一个 subprocess 日志
#     manifest.json                   任务矩阵和实际执行命令
#     status.json                     pending/running/success/failed/skipped 状态
#     seed_42/<algo>_<timestamp>/      训练脚本实际输出目录
#     seed_2026/<algo>_<timestamp>/    训练脚本实际输出目录
#
# 成功判定：
#   子进程退出码为 0，并且最新 run 目录里存在 final_policy.pt 和 train_result.json，
#   才会把任务标记为 success。如果 best_policy.pt 缺失，只记录 warning，不直接判失败。

from __future__ import annotations

import argparse
import copy
import json
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import ensure_dir, load_yaml, resolve_output_path, save_json


DEFAULT_SEEDS = [33, 42, 123, 2026]
DEFAULT_ALGORITHMS = ["dqn", "a2c", "ppo", "ca_mppo"]
EXPECTED_BASE_SEED = 22
EXPECTED_TOTAL_STEPS = 3_000_000
TRAIN_TIME_BUDGET = 50.0

ALGO_SPECS = {
    "dqn": {
        "config": ROOT / "configs" / "dqn_seed22_3m.yaml",
        "script": ROOT / "algos" / "train_dqn.py",
    },
    "a2c": {
        "config": ROOT / "configs" / "a2c_seed22_3m.yaml",
        "script": ROOT / "algos" / "train_a2c.py",
    },
    "ppo": {
        "config": ROOT / "configs" / "ppo_seed22_3m.yaml",
        "script": ROOT / "algos" / "train_ppo.py",
    },
    "ca_mppo": {
        "config": ROOT / "configs" / "ca_mppo_seed22_3m.yaml",
        "script": ROOT / "algos" / "train_ca_mppo.py",
    },
}


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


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


def parse_algorithm_values(values: list[str] | None) -> list[str]:
    if not values:
        return list(DEFAULT_ALGORITHMS)
    parsed: list[str] = []
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if part:
                parsed.append(part)
    unknown = [algo for algo in parsed if algo not in ALGO_SPECS]
    if unknown:
        valid = ", ".join(ALGO_SPECS)
        raise SystemExit(f"Unknown algorithm(s): {', '.join(unknown)}. Valid choices: {valid}")
    if len(set(parsed)) != len(parsed):
        raise SystemExit(f"Duplicate algorithms are not allowed: {parsed}")
    return parsed


def changed_paths(left: Any, right: Any, prefix: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    if isinstance(left, dict) and isinstance(right, dict):
        paths: list[tuple[str, ...]] = []
        keys = set(left) | set(right)
        for key in sorted(keys):
            paths.extend(changed_paths(left.get(key), right.get(key), prefix + (str(key),)))
        return paths
    if left != right:
        return [prefix]
    return []


def validate_base_config(algo: str, config: dict[str, Any], config_path: Path) -> None:
    training = config.get("training")
    if not isinstance(training, dict):
        raise SystemExit(f"{config_path} missing training section")

    base_seed = int(training.get("seed"))
    if base_seed != EXPECTED_BASE_SEED:
        raise SystemExit(
            f"{config_path} is expected to be a seed {EXPECTED_BASE_SEED} template, "
            f"but training.seed is {base_seed}"
        )

    max_epoch = int(training.get("max_epoch"))
    step_per_epoch = int(training.get("step_per_epoch"))
    total_steps = max_epoch * step_per_epoch
    if total_steps != EXPECTED_TOTAL_STEPS:
        raise SystemExit(
            f"{algo} template budget is {total_steps}, expected {EXPECTED_TOTAL_STEPS}: {config_path}"
        )


def write_seed_config(algo: str, seed: int, config_dir: Path) -> Path:
    spec = ALGO_SPECS[algo]
    base_config_path = Path(spec["config"])
    base_config = load_yaml(base_config_path)
    validate_base_config(algo, base_config, base_config_path)

    seed_config = copy.deepcopy(base_config)
    seed_config["training"]["seed"] = int(seed)
    seed_config.setdefault("env_config", {})["time_budget"] = TRAIN_TIME_BUDGET
    diffs = changed_paths(base_config, seed_config)
    allowed_diffs = {("env_config", "time_budget"), ("training", "seed")}
    unexpected_diffs = [path for path in diffs if path not in allowed_diffs]
    if unexpected_diffs:
        formatted = [".".join(path) for path in unexpected_diffs]
        raise SystemExit(f"Unexpected config changes for {algo} seed {seed}: {formatted}")
    if ("training", "seed") not in diffs:
        raise SystemExit(f"Generated config did not change training.seed for {algo} seed {seed}")
    if float(seed_config.get("env_config", {}).get("time_budget", -1.0)) != TRAIN_TIME_BUDGET:
        raise SystemExit(f"Generated config time_budget is not {TRAIN_TIME_BUDGET} for {algo} seed {seed}")

    out_path = config_dir / f"{algo}_seed{seed}_3m.yaml"
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(seed_config, f, sort_keys=False, allow_unicode=True)
    return out_path


def build_task(algo: str, seed: int, config_path: Path, out_root: Path, log_dir: Path, python_bin: str, device: str) -> dict[str, Any]:
    spec = ALGO_SPECS[algo]
    task_id = f"{algo}_seed{seed}"
    seed_output_root = out_root / f"seed_{seed}"
    command = [
        python_bin,
        str(spec["script"]),
        "--config",
        str(config_path),
        "--device",
        device,
        "--output-root",
        str(seed_output_root),
    ]
    return {
        "id": task_id,
        "algorithm": algo,
        "seed": seed,
        "base_config": str(spec["config"]),
        "generated_config": str(config_path),
        "train_script": str(spec["script"]),
        "output_root": str(seed_output_root),
        "log_path": str(log_dir / f"{task_id}.log"),
        "command": command,
    }


def validate_completed_run(task: dict[str, Any], run_dir: Path) -> tuple[bool, str]:
    final_path = run_dir / "final_policy.pt"
    train_result_path = run_dir / "train_result.json"
    if not final_path.is_file() or not train_result_path.is_file():
        return False, "missing final_policy.pt/train_result.json"
    if not run_dir.name.startswith(f"{task['algorithm']}_"):
        return False, f"run dir {run_dir.name} does not match algorithm {task['algorithm']}"

    try:
        checkpoint = torch.load(final_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        return False, f"failed to read checkpoint metadata: {exc}"

    cfg_data = checkpoint.get("config") if isinstance(checkpoint, dict) else None
    if not isinstance(cfg_data, dict):
        return False, "checkpoint has no config metadata"
    training = cfg_data.get("training", {})
    env_config = cfg_data.get("env_config", {})

    seed = int(training.get("seed", -1))
    if seed != int(task["seed"]):
        return False, f"checkpoint seed {seed} != expected {task['seed']}"

    time_budget = float(env_config.get("time_budget", -1.0))
    if abs(time_budget - TRAIN_TIME_BUDGET) > 1e-9:
        return False, f"checkpoint time_budget {time_budget} != expected {TRAIN_TIME_BUDGET}"

    return True, "ok"


def find_completed_run(task: dict[str, Any]) -> tuple[Path | None, str | None]:
    output_root = Path(task["output_root"])
    if not output_root.is_dir():
        return None, None
    candidates = sorted(
        [path for path in output_root.glob(f"{task['algorithm']}_*") if path.is_dir()],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    last_reason: str | None = None
    for run_dir in candidates:
        ok, reason = validate_completed_run(task, run_dir)
        if ok:
            return run_dir, None
        last_reason = f"{run_dir}: {reason}"
    return None, last_reason


def list_run_dirs(task: dict[str, Any]) -> set[Path]:
    output_root = Path(task["output_root"])
    if not output_root.is_dir():
        return set()
    return {path.resolve() for path in output_root.glob(f"{task['algorithm']}_*") if path.is_dir()}


def latest_new_run(task: dict[str, Any], before: set[Path]) -> Path | None:
    output_root = Path(task["output_root"])
    if not output_root.is_dir():
        return None
    candidates = [path for path in output_root.glob(f"{task['algorithm']}_*") if path.is_dir()]
    new_candidates = [path for path in candidates if path.resolve() not in before]
    target = new_candidates or candidates
    if not target:
        return None
    return max(target, key=lambda path: path.stat().st_mtime)


def initial_status(tasks: list[dict[str, Any]], dry_run: bool) -> dict[str, Any]:
    return {
        "created_at": now_str(),
        "updated_at": now_str(),
        "dry_run": dry_run,
        "tasks": {
            task["id"]: {
                "status": "pending",
                "algorithm": task["algorithm"],
                "seed": task["seed"],
                "config": task["generated_config"],
                "log_path": task["log_path"],
            }
            for task in tasks
        },
    }


def load_status(status_path: Path, tasks: list[dict[str, Any]], dry_run: bool, resume: bool) -> dict[str, Any]:
    if resume and status_path.is_file():
        with open(status_path, "r", encoding="utf-8") as f:
            status = json.load(f)
        status.setdefault("tasks", {})
        for task in tasks:
            status["tasks"].setdefault(task["id"], {
                "status": "pending",
                "algorithm": task["algorithm"],
                "seed": task["seed"],
                "config": task["generated_config"],
                "log_path": task["log_path"],
            })
        status["dry_run"] = dry_run
        status["resumed_at"] = now_str()
        status["updated_at"] = now_str()
        return status
    return initial_status(tasks, dry_run=dry_run)


def update_task_status(status_path: Path, status_data: dict[str, Any], task_id: str, **fields: Any) -> None:
    status_data["tasks"][task_id].update(fields)
    status_data["updated_at"] = now_str()
    save_json(status_path, status_data)


def run_task(task: dict[str, Any], status: dict[str, Any], status_path: Path) -> bool:
    task_id = task["id"]
    log_path = Path(task["log_path"])
    ensure_dir(log_path.parent)
    before = list_run_dirs(task)
    command = task["command"]

    print(f"[seed_sweep] start {task_id}", flush=True)
    update_task_status(status_path, status, task_id, status="running", started_at=now_str(), command=command)

    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write("$ " + shlex.join(command) + "\n\n")
        log_file.flush()
        proc = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            returncode = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            update_task_status(status_path, status, task_id, status="interrupted", finished_at=now_str())
            raise

    run_dir = latest_new_run(task, before)
    has_required_outputs = bool(
        run_dir
        and (run_dir / "final_policy.pt").is_file()
        and (run_dir / "train_result.json").is_file()
    )
    best_missing = bool(run_dir and not (run_dir / "best_policy.pt").is_file())

    if returncode == 0 and has_required_outputs:
        update_task_status(
            status_path,
            status,
            task_id,
            status="success",
            finished_at=now_str(),
            returncode=returncode,
            run_dir=str(run_dir),
            warning="best_policy.pt missing" if best_missing else None,
        )
        print(f"[seed_sweep] success {task_id}: {run_dir}", flush=True)
        return True

    update_task_status(
        status_path,
        status,
        task_id,
        status="failed",
        finished_at=now_str(),
        returncode=returncode,
        run_dir=str(run_dir) if run_dir else None,
        reason="missing final_policy.pt/train_result.json" if returncode == 0 else "subprocess failed",
    )
    print(f"[seed_sweep] failed {task_id}; see {log_path}", flush=True)
    return False


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run multi-seed training for the four main algorithms")
    parser.add_argument("--seeds", nargs="*", default=None, help="Seeds, e.g. --seeds 33 42 123 2026")
    parser.add_argument("--algorithms", nargs="*", default=None, help="Algorithms: dqn a2c ppo ca_mppo")
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--output-root", default=None, type=str)
    parser.add_argument("--resume-root", default=None, type=str, help="Existing seed_sweep output root to resume from")
    parser.add_argument("--python", default=sys.executable, type=str, help="Python executable used for child training processes")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--skip-completed", action="store_true")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    seeds = parse_int_values(args.seeds, DEFAULT_SEEDS)
    algorithms = parse_algorithm_values(args.algorithms)

    if args.resume_root and args.output_root:
        raise SystemExit("Use either --resume-root or --output-root, not both")

    if args.resume_root:
        out_root = ensure_dir(resolve_output_path(args.resume_root))
        resume = True
    elif args.output_root:
        out_root = ensure_dir(resolve_output_path(args.output_root))
        resume = False
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_root = ensure_dir(ROOT / "checkpoints" / f"seed_sweep_3m_{timestamp}")
        resume = False
    config_dir = ensure_dir(out_root / "_configs")
    log_dir = ensure_dir(out_root / "_logs")

    tasks: list[dict[str, Any]] = []
    for seed in seeds:
        for algo in algorithms:
            config_path = write_seed_config(algo, seed, config_dir)
            tasks.append(build_task(algo, seed, config_path, out_root, log_dir, args.python, args.device))

    manifest = {
        "created_at": now_str(),
        "repo_root": str(ROOT),
        "output_root": str(out_root),
        "seeds": seeds,
        "algorithms": algorithms,
        "device": args.device,
        "python": args.python,
        "train_time_budget": TRAIN_TIME_BUDGET,
        "dry_run": bool(args.dry_run),
        "resume": resume,
        "tasks": tasks,
    }
    save_json(out_root / "manifest.json", manifest)

    status_path = out_root / "status.json"
    status = load_status(status_path, tasks, dry_run=bool(args.dry_run), resume=resume)
    save_json(status_path, status)

    print(f"[seed_sweep] output_root: {out_root}")
    if resume:
        print("[seed_sweep] resume mode: completed tasks will be skipped automatically")
    for task in tasks:
        print("[seed_sweep] task:", shlex.join(task["command"]))

    if args.dry_run:
        print("[seed_sweep] dry-run only; no training started")
        return 0

    failed = False
    try:
        for task in tasks:
            if resume or args.skip_completed:
                completed, skip_reason = find_completed_run(task)
                if completed:
                    update_task_status(
                        status_path,
                        status,
                        task["id"],
                        status="skipped",
                        finished_at=now_str(),
                        run_dir=str(completed),
                        reason="completed run already exists and matches current config",
                    )
                    print(f"[seed_sweep] skipped {task['id']}: {completed}", flush=True)
                    continue
                if skip_reason:
                    update_task_status(
                        status_path,
                        status,
                        task["id"],
                        status="pending",
                        stale_run=skip_reason,
                    )
                    print(f"[seed_sweep] stale completed run ignored for {task['id']}: {skip_reason}", flush=True)

            ok = run_task(task, status, status_path)
            if not ok:
                failed = True
                if not args.continue_on_error:
                    break
    except KeyboardInterrupt:
        print("[seed_sweep] interrupted", file=sys.stderr)
        return 130

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
