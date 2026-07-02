from __future__ import annotations

import argparse
import dataclasses
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from tianshou.data import Batch

from laserenv import EnvConfig
from laserenv.cnw_weed_loader import (
    DENSITY_RANGES,
    classify_sessions_by_density,
    load_density_sessions,
)
from envs.env_factory import make_env
from eval.metrics import aggregate_episodes
from eval.plotting import plot_episode, plot_statistics
from utils import (
    DEFAULT_EVAL_SEEDS,
    build_env_config,
    load_or_create_eval_seeds,
    resolve_output_path,
    save_json,
)


def _build_episode_record(
    info: dict[str, Any],
    ep_reward: float,
    max_temp: float,
    mean_temp: float,
    cfg: EnvConfig,
    session: str = "synthetic",
    *,
    speed_sum: float = 0.0,
    speed_count: int = 0,
    terminated: bool = False,
    final_temp: float = 0.0,
) -> dict[str, Any]:
    eps = 1e-6
    total_weight = max(float(info.get("total_weight_sum", 1.0)), eps)
    missed_weight = float(info.get("missed_weight_sum", 0.0))
    w_hit = (total_weight - missed_weight) / total_weight

    temp_safety = 1.0 - np.clip(
        (max_temp - cfg.t_ambient) / (cfg.t_max - cfg.t_ambient), 0, 1
    )
    step_eff = w_hit * (1.0 - np.clip(info.get("step", 0) / cfg.max_steps, 0, 1))
    time_eff = w_hit * (1.0 - np.clip(info.get("total_time", 0.0) / cfg.time_budget, 0, 1))
    score = (
        cfg.eval_w_hit_rate * w_hit
        + cfg.eval_w_temp_safety * temp_safety
        + cfg.eval_w_step_eff * step_eff
        + cfg.eval_w_time_eff * time_eff
    ) * 100.0

    destroyed = int(info.get("destroyed", 0))
    total_weeds = int(info.get("total_weeds", 0))

    avg_speed = float(speed_sum) / max(int(speed_count), 1)
    # 严格贴合消融定义:只有 env 主动 terminate 且末步温度到上限附近,才算过热
    overheated = 1.0 if bool(terminated) and float(final_temp) >= cfg.t_max - 1e-3 else 0.0

    return {
        "session": session,
        "reward": float(ep_reward),
        "w_hit": float(w_hit),
        "score": float(score),
        "time": float(info.get("total_time", 0.0)),
        "total_weeds": total_weeds,
        "max_temp": float(max_temp),
        "destroyed": destroyed,
        "missed": int(info.get("missed", 0)),
        "hit_rate": destroyed / max(total_weeds, 1),
        "spot_dist": float(info.get("total_spot_dist", 0.0)),
        "mean_temp": float(mean_temp),
        "temp_rise": float(max_temp - cfg.t_ambient),
        "thermal_integral": float(info.get("thermal_integral", 0.0)),
        "total_weight": float(info.get("total_weight_sum", 0.0)),
        "missed_weight": float(info.get("missed_weight_sum", 0.0)),
        "avg_speed": avg_speed,
        "overheated": overheated,
        "temp_safety": float(temp_safety),
        "step_eff": float(step_eff),
        "time_eff": float(time_eff),
    }


def load_eval_seeds(path: str | Path | None = None, count: int = 100) -> list[int]:
    if path is None:
        # 默认 seed 从 42 开始按 count 生成,不被 DEFAULT_EVAL_SEEDS 的长度(100)截断
        return [42 + i for i in range(count)]
    return load_or_create_eval_seeds(path, count=count)


def evaluate_policy(
    policy,
    cfg: EnvConfig,
    seed_list: list[int],
    session: str = "synthetic",
    collect_trajectory: bool = False,
    plot_episode_idx: int | None = None,
    no_motion: bool = False,
) -> dict[str, Any]:
    policy.eval()
    if hasattr(policy, "set_eps"):
        policy.set_eps(0.0)

    env = make_env(cfg=cfg, seed=0, no_motion=no_motion)
    inner_env = env.unwrapped
    task_dim = int(inner_env.cfg.task_dim)
    episode_records: list[dict[str, Any]] = []

    best_episode = None
    best_reward = -np.inf
    pinned_episode = None

    for ep_idx, seed in enumerate(seed_list):
        obs, _ = env.reset(seed=seed)
        done = False
        terminated = False
        ep_reward = 0.0
        # fallback 值严格对齐上游 evaluate.py:757,772 —— 用 0.0 / 0 而不是
        # cfg.t_ambient,避免 info 缺 "temperature" 键时指标和 CA-MPPO 偏离
        max_temp = 0.0
        final_temp = 0.0
        temp_sum = 0.0
        temp_count = 0
        speed_sum = 0.0
        speed_count = 0

        trajectory: list[dict[str, Any]] | None = [] if collect_trajectory else None
        destroyed_positions: list[tuple[float, float]] | None = [] if collect_trajectory else None
        weed_positions: list[tuple[float, float, float]] | None = None
        prev_destroyed = 0
        if collect_trajectory:
            weed_positions = [
                (float(w.world_x), float(w.world_y), float(w.weight))
                for w in inner_env._all_weeds
            ]

        while not done:
            batch = Batch(obs=Batch(obs=[obs["obs"]], mask=[obs["mask"]]), info={})
            with torch.no_grad():
                result = policy(batch)
            action = int(result.act[0])

            robot_y_before = float(inner_env._robot_y) if collect_trajectory else 0.0

            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            ep_reward += float(reward)
            cur_temp = float(info.get("temperature", 0))
            max_temp = max(max_temp, cur_temp)
            final_temp = cur_temp
            temp_sum += cur_temp
            temp_count += 1
            speed_sum += float(info.get("current_speed", 0.0))
            speed_count += 1

            if collect_trajectory:
                cur_destroyed = int(info.get("destroyed", 0))
                if cur_destroyed > prev_destroyed:
                    destroyed_positions.append((
                        float(inner_env._spot_x),
                        float(inner_env._spot_y) + robot_y_before,
                    ))
                prev_destroyed = cur_destroyed

                trajectory.append({
                    "spot_x": float(inner_env._spot_x),
                    "spot_y": float(inner_env._spot_y) + float(inner_env._robot_y),
                    "temp": float(info.get("temperature", 0)),
                    "speed": float(info.get("current_speed", 0)),
                    "motion": action // task_dim,
                })

        mean_temp = temp_sum / max(temp_count, 1)
        record = _build_episode_record(
            info,
            ep_reward,
            max_temp,
            mean_temp,
            cfg,
            session=session,
            speed_sum=speed_sum,
            speed_count=speed_count,
            terminated=terminated,
            final_temp=final_temp,
        )
        episode_records.append(record)

        if collect_trajectory:
            snapshot = {
                "weed_positions": weed_positions,
                "trajectory": trajectory,
                "destroyed_positions": destroyed_positions,
                "reward": ep_reward,
                "hit_rate": record["hit_rate"],
            }
            if ep_reward > best_reward:
                best_reward = ep_reward
                best_episode = snapshot
            if plot_episode_idx is not None and ep_idx == plot_episode_idx:
                pinned_episode = snapshot

    env.close()

    result: dict[str, Any] = {
        "metrics": aggregate_episodes(episode_records),
        "per_episode": episode_records,
    }
    if collect_trajectory:
        result["best_episode"] = best_episode
        result["pinned_episode"] = pinned_episode
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a saved Tianshou baseline policy")
    # --cnw-density list 模式不需要 checkpoint / algorithm / config,所以这三个改成非必需,
    # 然后在 main() 里按模式分支做具体校验。
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--algorithm", type=str, default=None, choices=["dqn", "a2c", "ppo", "ca_mppo", "set_attn_mppo"])
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--eval-seeds", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output", type=str, default=None,
                        help="结果 JSON 写入路径;相对路径相对当前工作目录解析,"
                             "以 `/` 或 `\\` 开头的非盘符路径会按 cwd 相对处理")
    # ── 可视化参数(对齐上游 evaluate.py) ────────────────────
    parser.add_argument("--plot", action="store_true", help="生成 best_episode 与 eval_statistics 可视化")
    parser.add_argument("--plot-dir", type=str, default=None,
                        help="可视化输出目录;默认 results/plots/<algo>_<timestamp>")
    parser.add_argument("--plot-episode", type=int, default=None,
                        help="指定回合索引用于可视化(默认为 best 回合)")
    # ── CropAndWeed 参数(对齐上游 evaluate.py / run_baselines.py) ───────────
    parser.add_argument("--cnw-session", type=str, default=None,
                        help="CropAndWeed session 名称 (如 ave-0037),启用真实杂草分布")
    parser.add_argument("--cnw-bbox-dir", type=str, default=None,
                        help="CropAndWeed bbox CSV 目录 (默认自动推断)")
    parser.add_argument("--cnw-density", type=str, default=None,
                        choices=["low", "medium", "high", "all", "list"],
                        help="按密度等级评估 (low/medium/high/all/list);"
                             "list 模式仅打印分组,不需要 checkpoint")
    return parser


def _resolve_plot_dir(arg_value: str | None, algo: str) -> str:
    if arg_value:
        return arg_value
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return str(ROOT / "results" / "plots" / f"{algo}_{timestamp}")


def _print_density_list(bbox_dir: str) -> None:
    groups = classify_sessions_by_density(bbox_dir)
    print("\nCropAndWeed density classification")
    print(f"  bbox_dir: {bbox_dir or '<auto>'}")
    for level, pairs in groups.items():
        lo, hi = DENSITY_RANGES[level]
        print(f"  {level.upper():7s} ({lo:2d}-{hi:2d} weeds): {len(pairs)} sessions")
        for name, count in pairs:
            print(f"    {name:<14s} {count:3d} weeds")


def _evaluate_density_level(
    policy,
    base_cfg: EnvConfig,
    level: str,
    seed_list: list[int],
) -> dict[str, Any]:
    """对单个密度等级的所有 session 聚合评估。"""
    sessions = load_density_sessions(level)
    lo, hi = DENSITY_RANGES[level]
    print(f"\n── {level.upper()} ({lo}-{hi} weeds) ── {len(sessions)} sessions")

    combined_records: list[dict[str, Any]] = []
    for i, session_name in enumerate(sessions, 1):
        session_cfg = dataclasses.replace(base_cfg, cnw_session=session_name)
        print(f"  [{i:3d}/{len(sessions)}] {session_name} ...", end=" ", flush=True)
        try:
            result = evaluate_policy(policy, session_cfg, seed_list, session=session_name)
            combined_records.extend(result["per_episode"])
            weeds = [e["total_weeds"] for e in result["per_episode"]]
            print(f"{len(result['per_episode'])} eps, weeds={min(weeds)}-{max(weeds)}")
        except Exception as exc:
            print(f"ERROR: {exc}")

    return {
        "level": level,
        "range": [lo, hi],
        "num_sessions": len(sessions),
        "num_episodes": len(combined_records),
        "metrics": aggregate_episodes(combined_records) if combined_records else {},
        "per_episode": combined_records,
    }


def main() -> None:
    from algos.train_a2c import build_a2c_policy
    from algos.train_ca_mppo import build_ca_mppo_policy, build_set_attn_mppo_policy
    from algos.train_dqn import build_dqn_policy
    from algos.train_ppo import build_ppo_policy
    from utils import load_yaml

    args = build_arg_parser().parse_args()

    # ── CropAndWeed 参数互斥校验 ──────────────────────────────
    if args.cnw_session and args.cnw_density:
        raise SystemExit("--cnw-session 与 --cnw-density 不能同时指定")

    # ── list 模式:不需要 checkpoint / algorithm / config,单独走 ─────
    if args.cnw_density == "list":
        bbox_dir = args.cnw_bbox_dir or ""
        # 若给了 --config,从 YAML 里 fallback 读 bbox_dir
        if not bbox_dir and args.config:
            cfg_data = load_yaml(args.config)
            bbox_dir = cfg_data.get("env_config", {}).get("cnw_bbox_dir", "") or ""
        _print_density_list(bbox_dir)
        return

    # ── 非 list 模式,以下三个参数必需 ─────────────────────────
    missing = [name for name, val in (
        ("--checkpoint", args.checkpoint),
        ("--algorithm", args.algorithm),
        ("--config", args.config),
    ) if val is None]
    if missing:
        raise SystemExit(f"以下参数必须提供(除非 --cnw-density list): {', '.join(missing)}")

    cfg_data = load_yaml(args.config)
    env_cfg = build_env_config(cfg_data.get("env_config", {}))

    # CLI > YAML > default,只在 CLI 显式给出时覆盖
    if args.cnw_session is not None:
        env_cfg = dataclasses.replace(env_cfg, cnw_session=args.cnw_session)
    if args.cnw_bbox_dir is not None:
        env_cfg = dataclasses.replace(env_cfg, cnw_bbox_dir=args.cnw_bbox_dir)

    seed_list = load_eval_seeds(args.eval_seeds, count=args.episodes)

    if args.algorithm == "dqn":
        policy, _optim, _meta = build_dqn_policy(cfg_data, env_cfg, args.device)
    elif args.algorithm == "a2c":
        policy, _optim, _meta = build_a2c_policy(cfg_data, env_cfg, args.device)
    elif args.algorithm == "ppo":
        policy, _optim, _meta = build_ppo_policy(cfg_data, env_cfg, args.device)
    elif args.algorithm == "ca_mppo":
        policy, _optim, _meta = build_ca_mppo_policy(cfg_data, env_cfg, args.device)
    else:
        policy, _optim, _meta = build_set_attn_mppo_policy(cfg_data, env_cfg, args.device)

    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    policy.load_state_dict(checkpoint["policy"])

    # ── 密度分组评估分支 ────────────────────────────────────
    if args.cnw_density in ("low", "medium", "high", "all"):
        if args.plot:
            print("[WARN] --plot 在 --cnw-density 模式下未启用(跨 session 无统一 best_episode)")
        levels = ["low", "medium", "high"] if args.cnw_density == "all" else [args.cnw_density]
        per_density = {
            level: _evaluate_density_level(policy, env_cfg, level, seed_list)
            for level in levels
        }
        payload = {
            "algorithm": args.algorithm,
            "checkpoint": args.checkpoint,
            "cnw_density": args.cnw_density,
            "episodes_per_session": len(seed_list),
            "per_density": per_density,
        }
        if args.output:
            save_json(resolve_output_path(args.output), payload)
        # 简表打印
        print(f"\n{'═'*90}")
        print(f"  Density sensitivity — {args.algorithm}")
        print(f"{'═'*90}")
        print(f"  {'Level':<8s} {'Sess':>5s} {'Eps':>5s} {'Hit%':>6s} {'W-Hit%':>7s}"
              f" {'Reward':>8s} {'MaxT':>6s} {'W-Move':>7s}")
        for level in levels:
            d = per_density[level]
            if not d["metrics"]:
                print(f"  {level.upper():<8s} {d['num_sessions']:>5d} {0:>5d}  (no data)")
                continue
            m = d["metrics"]
            print(f"  {level.upper():<8s} {d['num_sessions']:>5d} {d['num_episodes']:>5d}"
                  f" {m['avg_hit']:>5.1%} {m['avg_w_hit']:>6.1%}"
                  f" {m['avg_reward']:>8.2f} {m['avg_max_temp']:>6.1f}"
                  f" {m['weighted_move_eff']:>7.2f}")
        return

    # ── 单 session / synthetic 原分支 ─────────────────────
    result = evaluate_policy(
        policy,
        env_cfg,
        seed_list,
        session=env_cfg.cnw_session or "synthetic",
        collect_trajectory=args.plot,
        plot_episode_idx=args.plot_episode,
    )

    payload = {
        "algorithm": args.algorithm,
        "checkpoint": args.checkpoint,
        "cnw_session": env_cfg.cnw_session or None,
        "num_episodes": len(seed_list),
        "metrics": result["metrics"],
        "per_episode": result["per_episode"],
    }

    if args.output:
        out_path = resolve_output_path(args.output)
        save_json(out_path, payload)
        print(f"[evaluate] wrote {out_path}")
    else:
        print(payload["metrics"])

    if args.plot:
        plot_dir = _resolve_plot_dir(args.plot_dir, args.algorithm)
        episode_to_plot = result.get("pinned_episode") or result.get("best_episode")
        if args.plot_episode is not None and result.get("pinned_episode") is None:
            print(f"\n[WARN] --plot-episode {args.plot_episode} 超出范围 (共 {len(seed_list)} 回合), 退回 best_episode")

        try:
            if episode_to_plot is not None:
                plot_episode(episode_to_plot, plot_dir, args.algorithm, env_cfg)

            per_ep = result["per_episode"]
            eps_const = 1e-6
            rewards = [e["reward"] for e in per_ep]
            hit_rates = [e["hit_rate"] for e in per_ep]
            max_temps = [e["max_temp"] for e in per_ep]
            weighted_miss_ratios = [
                e["missed_weight"] / max(e["total_weight"], eps_const) for e in per_ep
            ]
            spot_dist = [e["spot_dist"] for e in per_ep]
            move_effs = [
                e["destroyed"] / max(e["spot_dist"], eps_const) if e["spot_dist"] >= eps_const else 0.0
                for e in per_ep
            ]
            plot_statistics(
                rewards, hit_rates, max_temps,
                weighted_miss_ratios, spot_dist, move_effs,
                plot_dir, args.algorithm,
            )
        except Exception as e:
            print(f"\n[ERROR] Failed to generate plots: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
