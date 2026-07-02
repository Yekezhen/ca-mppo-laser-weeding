"""Heuristic baseline runner for LaserWeedingEnv.

Evaluates the three rule-based policies (Nearest-Neighbor, Density-Aware,
EDF-Motion) across synthetic distributions or CropAndWeed sessions,
prints a comparison table, and optionally writes best-episode and
comparison plots.

Ported from the retired upstream repo's run_baselines.py with the
RL evaluation path intentionally removed; Tianshou learned-policy
evaluation lives in eval/evaluate.py.

────────────────────────────────────────────────────────────────────
使用方法 (usage)
────────────────────────────────────────────────────────────────────

# 合成分布, 三条启发式一起跑 (图表落到 baseline_results/)
python scripts/run_baselines.py --baseline all --episodes 50 --seed 42 \
    --output-dir baseline_results

# 单条启发式
python scripts/run_baselines.py --baseline nearest    --episodes 50
python scripts/run_baselines.py --baseline density    --episodes 50
python scripts/run_baselines.py --baseline edf_motion --episodes 50

# 只看 CropAndWeed 密度分组, 不跑评估
python scripts/run_baselines.py --cnw-density list

# 按密度跑 (low / medium / high / all)
python scripts/run_baselines.py --baseline all --cnw-density low --episodes 10
python scripts/run_baselines.py --baseline all --cnw-density all --episodes 10

# 跑单个 CropAndWeed session
python scripts/run_baselines.py --baseline all --cnw-session ave-0037 --episodes 10

# 所有结果 (图表 + 聚合指标 JSON) 都写到 --output-dir.
# JSON 自动落盘, 不需要额外开关; 文件名 baseline_results_<YYYYmmdd_HHMMSS>.json,
# 内含每个 baseline 的聚合指标, 所有 float 保留 3 位小数.
"""
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from laserenv import EnvConfig, LaserWeedingEnv, MOTION_ACCEL, MOTION_KEEP, MOTION_DECEL
from laserenv.heuristics import BaseHeuristic, create_baseline, get_baseline_names
from laserenv.cnw_weed_loader import (
    DENSITY_RANGES,
    classify_sessions_by_density,
    load_density_sessions,
)
from utils import resolve_output_path


# ══════════════════════════════════════════════════════════════
# 结果落盘 (JSON, 3 位小数)
# ══════════════════════════════════════════════════════════════

# 写入 JSON 时只保留这些聚合字段;per-episode 的大数组留在内存里给绘图用。
SUMMARY_KEYS = (
    "name",
    "composite_score",
    "avg_reward",
    "avg_hit_rate",
    "avg_w_hit_rate",
    "avg_destroyed",
    "avg_missed",
    "avg_steps",
    "avg_time",
    "avg_max_temp",
    "avg_mean_temp",
    "avg_speed",
    "temp_safety",
    "step_efficiency",
    "time_efficiency",
    "thermal_integral_eff",
    "weighted_miss_ratio",
    "move_efficiency",
    "weighted_move_efficiency",
)


def _round_floats(obj, ndigits: int = 3):
    """递归把 float / numpy 浮点四舍五入到 ndigits 位;numpy int 还原成 Python int 以便 JSON 序列化。"""
    if isinstance(obj, (np.floating, float)):
        return round(float(obj), ndigits)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_floats(v, ndigits) for v in obj]
    return obj


def _summarize_result(result: dict) -> dict:
    item = {k: result[k] for k in SUMMARY_KEYS if k in result}
    if "_n_sessions" in result:
        item["sessions"] = int(result["_n_sessions"])
    if "per_density" in result:
        item["per_density"] = result["per_density"]
    return item


def _save_results_json(results_list: list, output_dir: str, args) -> Path:
    """把每个 baseline 的聚合指标按 3 位小数写到 output_dir/baseline_results_<ts>.json。"""
    out_dir_path = Path(output_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir_path / f"baseline_results_{timestamp}.json"

    payload = {
        "timestamp": timestamp,
        "args": {
            "baseline": args.baseline,
            "episodes": args.episodes,
            "seed": args.seed,
            "cnw_session": args.cnw_session,
            "cnw_density": args.cnw_density,
            "time_budget": args.time_budget,
            "num_weeds_min": args.num_weeds_min,
            "num_weeds_max": args.num_weeds_max,
            "sparse_ratio": args.sparse_ratio,
            "cluster_ratio": args.cluster_ratio,
            "band_ratio": args.band_ratio,
            "align_scene": args.align_scene,
        },
        "results": [_summarize_result(r) for r in results_list],
    }
    payload = _round_floats(payload, 3)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n  Results JSON saved: {out_path}")
    return out_path


# ══════════════════════════════════════════════════════════════
# 单策略评估
# ══════════════════════════════════════════════════════════════

def evaluate_baseline(
    policy: BaseHeuristic,
    cfg: EnvConfig,
    episodes: int,
    seed: int,
    verbose: bool = True,
    align_scene: bool = False,
    plot_episode: "int | None" = None,
) -> dict:
    """运行基线策略 N 个 episode, 返回统计数据字典。

    指标体系与 eval/evaluate.py 的 v3 composite score 保持一致。
    """
    env = LaserWeedingEnv(cfg=cfg, seed=seed)

    all_rewards = []
    all_destroyed = []
    all_missed = []
    all_steps = []
    all_max_temps = []
    all_total_weeds = []
    all_weighted_miss = []
    all_spot_dist = []
    all_total_weight = []
    all_total_times = []
    all_thermal_integrals = []
    all_mean_temps = []
    all_speeds = []

    best_episode_data = None
    best_reward = -np.inf
    pinned_episode_data = None

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Baseline: {policy.name}")
        print(f"  Episodes: {episodes}")
        print(f"{'='*60}")

    for ep in range(episodes):
        if align_scene:
            obs, info = env.reset(seed=seed + ep)
        else:
            obs, info = env.reset()
        policy.reset()
        done = False
        ep_reward = 0.0
        max_temp = 0.0
        temp_sum = 0.0
        temp_count = 0
        trajectory = []

        task_dim = cfg.task_dim
        weed_positions = [
            (w.world_x, w.world_y, w.weight) for w in env._all_weeds
        ]
        destroyed_positions = []
        prev_destroyed = 0

        while not done:
            action = policy.select_action(env)

            robot_y_before = env._robot_y
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_reward += reward
            step_temp = info.get("temperature", 0)
            max_temp = max(max_temp, step_temp)
            temp_sum += step_temp
            temp_count += 1

            cur_destroyed = info.get("destroyed", 0)
            if cur_destroyed > prev_destroyed:
                destroyed_positions.append((
                    env._spot_x,
                    env._spot_y + robot_y_before,
                ))
            prev_destroyed = cur_destroyed

            act_int = int(action)
            trajectory.append({
                "spot_x": env._spot_x,
                "spot_y": env._spot_y + env._robot_y,
                "temp": info.get("temperature", 0),
                "speed": info.get("current_speed", 0),
                "motion": act_int // task_dim,
            })

        hit_rate = info.get("hit_rate", 0)
        destroyed = info.get("destroyed", 0)
        missed = info.get("missed", 0)
        steps = info.get("step", 0)

        all_rewards.append(ep_reward)
        all_destroyed.append(destroyed)
        all_missed.append(missed)
        all_steps.append(steps)
        all_max_temps.append(max_temp)
        all_total_weeds.append(info.get("total_weeds", 0))
        all_weighted_miss.append(info.get("missed_weight_sum", 0.0))
        all_spot_dist.append(info.get("total_spot_dist", 0.0))
        all_total_weight.append(info.get("total_weight_sum", 1.0))
        all_total_times.append(info.get("total_time", 0.0))
        all_thermal_integrals.append(info.get("thermal_integral", 0.0))
        all_mean_temps.append(temp_sum / max(temp_count, 1))
        all_speeds.append(
            float(np.mean([t["speed"] for t in trajectory])) if trajectory else 0.0
        )

        if ep_reward > best_reward:
            best_reward = ep_reward
            best_episode_data = {
                "weed_positions": weed_positions,
                "trajectory": trajectory,
                "destroyed_positions": destroyed_positions,
                "reward": ep_reward,
                "hit_rate": hit_rate,
            }

        if plot_episode is not None and ep == plot_episode:
            pinned_episode_data = {
                "weed_positions": weed_positions,
                "trajectory": trajectory,
                "destroyed_positions": destroyed_positions,
                "reward": ep_reward,
                "hit_rate": hit_rate,
            }

        if verbose:
            status = "OK" if hit_rate > 0.5 else "NO"
            print(
                f"  [{status}] Episode {ep+1:3d}: "
                f"reward={ep_reward:7.2f}  "
                f"hit_rate={hit_rate:.1%}  "
                f"destroyed={destroyed:2d}  "
                f"missed={missed:2d}  "
                f"steps={steps:3d}  "
                f"max_temp={max_temp:.1f} degC"
            )

    env.close()

    if pinned_episode_data is not None:
        best_episode_data = pinned_episode_data
    elif plot_episode is not None and verbose:
        print(f"  [WARN] --plot-episode {plot_episode} 超出范围 (共 {episodes} 回合), 退回 best_episode")

    # ── v3 composite score ────────────────────────────────────
    EPS = 1e-6
    per_w_hit = []
    per_temp_safety = []
    per_step_eff = []
    per_time_eff = []
    per_score = []

    for i in range(len(all_rewards)):
        tw = max(all_total_weight[i], EPS)
        mw = all_weighted_miss[i]
        w_hit_i = (tw - mw) / tw

        ts_i = 1.0 - np.clip(
            (all_max_temps[i] - cfg.t_ambient) / (cfg.t_max - cfg.t_ambient), 0, 1
        )

        se_i = w_hit_i * (1.0 - np.clip(all_steps[i] / cfg.max_steps, 0, 1))
        te_i = w_hit_i * (1.0 - np.clip(all_total_times[i] / cfg.time_budget, 0, 1))

        s_i = (cfg.eval_w_hit_rate * w_hit_i
             + cfg.eval_w_temp_safety * ts_i
             + cfg.eval_w_step_eff * se_i
             + cfg.eval_w_time_eff * te_i)

        per_w_hit.append(w_hit_i)
        per_temp_safety.append(ts_i)
        per_step_eff.append(se_i)
        per_time_eff.append(te_i)
        per_score.append(s_i)

    composite_score = np.mean(per_score) * 100

    avg_hit_rate = np.mean([d / max(t, 1) for d, t
                            in zip(all_destroyed, all_total_weeds)])
    avg_destroyed = np.mean(all_destroyed)
    avg_max_temp = np.mean(all_max_temps)
    avg_mean_temp = float(np.mean(all_mean_temps))
    avg_speed = float(np.mean(all_speeds)) if all_speeds else 0.0

    weighted_miss_ratios = [
        mw / max(tw, EPS) for mw, tw in zip(all_weighted_miss, all_total_weight)
    ]
    avg_weighted_miss_ratio = np.mean(weighted_miss_ratios)

    move_effs = [
        d / max(s, EPS) if s >= EPS else 0.0
        for d, s in zip(all_destroyed, all_spot_dist)
    ]
    move_efficiency = np.mean(move_effs)

    weighted_move_effs = [
        (tw - mw) / max(s, EPS) if s >= EPS else 0.0
        for tw, mw, s in zip(all_total_weight, all_weighted_miss, all_spot_dist)
    ]
    weighted_move_efficiency = np.mean(weighted_move_effs)

    tie_effs = [
        d / max(ti, EPS) if ti >= EPS else 0.0
        for d, ti in zip(all_destroyed, all_thermal_integrals)
    ]
    thermal_integral_eff = np.mean(tie_effs)

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Evaluation Summary — {policy.name}")
        print(f"{'='*60}")
        print(f"  Episodes:         {episodes}")
        print(f"  Avg Reward:       {np.mean(all_rewards):.2f} +- {np.std(all_rewards):.2f}")
        print(f"  Avg Hit Rate:     {avg_hit_rate:.1%}")
        print(f"  Avg W-Hit Rate:   {np.mean(per_w_hit):.1%} +- {np.std(per_w_hit):.1%}")
        print(f"  Avg Destroyed:    {avg_destroyed:.1f}")
        print(f"  Avg Missed:       {np.mean(all_missed):.1f}")
        print(f"  Avg Steps:        {np.mean(all_steps):.1f}")
        print(f"  Avg Time:         {np.mean(all_total_times):.2f} s")
        print(f"  Avg Max Temp:     {avg_max_temp:.1f} degC")
        print(f"  Avg Mean Temp:    {avg_mean_temp:.1f} degC")
        print(f"  Avg Speed:        {avg_speed:.3f} m/s")
        print(f"{'-'*60}")
        print(f"  * Composite Score:    {composite_score:.1f}  (0-100)")
        print(f"  * Step Efficiency:    {np.mean(per_step_eff):.3f}")
        print(f"  * Time Efficiency:    {np.mean(per_time_eff):.3f}")
        print(f"  * Temp Safety:        {np.mean(per_temp_safety):.3f}")
        print(f"{'-'*60}")
        print(f"  TIE (w/degC·s):       {thermal_integral_eff:.4f}")
        print(f"  Weighted Miss Rate:   {avg_weighted_miss_ratio:.1%}")
        print(f"  Move Efficiency:      {move_efficiency:.2f} weeds/m")
        print(f"  W-Move Efficiency:    {weighted_move_efficiency:.2f} w-weeds/m")
        print(f"{'='*60}")

    return {
        "name": policy.name,
        "composite_score": composite_score,
        "avg_reward": float(np.mean(all_rewards)),
        "avg_hit_rate": avg_hit_rate,
        "avg_w_hit_rate": float(np.mean(per_w_hit)),
        "avg_destroyed": avg_destroyed,
        "avg_missed": float(np.mean(all_missed)),
        "avg_steps": float(np.mean(all_steps)),
        "avg_time": float(np.mean(all_total_times)),
        "avg_max_temp": avg_max_temp,
        "avg_mean_temp": avg_mean_temp,
        "avg_speed": avg_speed,
        "temp_safety": float(np.mean(per_temp_safety)),
        "step_efficiency": float(np.mean(per_step_eff)),
        "time_efficiency": float(np.mean(per_time_eff)),
        "thermal_integral_eff": float(thermal_integral_eff),
        "weighted_miss_ratio": avg_weighted_miss_ratio,
        "move_efficiency": move_efficiency,
        "weighted_move_efficiency": weighted_move_efficiency,
        "best_episode_data": best_episode_data,
        "all_rewards": all_rewards,
        "all_max_temps": all_max_temps,
        "all_mean_temps": all_mean_temps,
        "all_speeds": all_speeds,
        "all_thermal_integrals": all_thermal_integrals,
        "weighted_miss_ratios": weighted_miss_ratios,
        "all_spot_dist": all_spot_dist,
        "move_effs": move_effs,
        "weighted_move_effs": weighted_move_effs,
        "tie_effs": tie_effs,
        "per_w_hit": per_w_hit,
    }


# ══════════════════════════════════════════════════════════════
# 可视化
# ══════════════════════════════════════════════════════════════

MOTION_NAMES  = {MOTION_ACCEL: "ACCEL", MOTION_KEEP: "KEEP",
                 MOTION_DECEL: "DECEL"}
MOTION_COLORS = {MOTION_ACCEL: "#2ecc71", MOTION_KEEP: "#3498db",
                 MOTION_DECEL: "#e67e22"}


def _draw_weed_distribution(ax, data: dict, cfg: EnvConfig):
    """[子图1] 杂草分布 + 击打轨迹"""
    traj = data["trajectory"]
    ax.set_title("Weed Distribution & Strike Trajectory", fontsize=13)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m) — Forward Direction")

    for wy in np.linspace(0, cfg.road_length, 6):
        rect = plt.Rectangle(
            (-cfg.scan_range, wy - cfg.scan_range),
            2 * cfg.scan_range, 2 * cfg.scan_range,
            fill=False, edgecolor="gray", linestyle="--", alpha=0.3,
        )
        ax.add_patch(rect)

    wx = [p[0] for p in data["weed_positions"]]
    wy_list = [p[1] for p in data["weed_positions"]]
    weights = [p[2] for p in data["weed_positions"]]
    sizes = [w * 10 for w in weights]
    ax.scatter(wx, wy_list, s=sizes, c="green", alpha=0.6, label="Weeds", zorder=3)

    if data.get("destroyed_positions"):
        dx = [p[0] for p in data["destroyed_positions"]]
        dy = [p[1] for p in data["destroyed_positions"]]
        ax.scatter(dx, dy, s=60, c="red", marker="x", linewidths=1.5,
                   label="Destroyed", zorder=5)

    if traj:
        tx = [t["spot_x"] for t in traj]
        ty = [t["spot_y"] for t in traj]
        ax.plot(tx, ty, "r-", alpha=0.4, linewidth=0.8, label="Spot Trajectory")

    ax.set_xlim(-cfg.scan_range - 0.1, cfg.scan_range + 0.1)
    ax.set_ylim(-0.5, cfg.road_length + 0.5)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.2)


def _draw_temperature(ax, data: dict, cfg: EnvConfig):
    """[子图2] 激光温度曲线"""
    traj = data["trajectory"]
    ax.set_title("Laser Temperature Over Time", fontsize=13)
    ax.set_xlabel("Step")
    ax.set_ylabel("Temperature (°C)")

    temps = [t["temp"] for t in traj]
    ax.plot(temps, "b-", linewidth=1.2, label="Temperature")
    ax.axhline(y=cfg.t_warn, color="orange", linestyle="--",
               label=f"Warning ({cfg.t_warn}°C)")
    ax.axhline(y=cfg.t_max, color="red", linestyle="--",
               label=f"Overheat ({cfg.t_max}°C)")
    ax.axhline(y=cfg.t_ambient, color="green", linestyle=":", alpha=0.5,
               label=f"Ambient ({cfg.t_ambient}°C)")
    ax.set_ylim(cfg.t_ambient - 5, cfg.t_max + 10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)


def _draw_speed(ax, data: dict, cfg: EnvConfig):
    """[子图3] 底盘速度 & 运动动作"""
    traj = data["trajectory"]
    ax.set_title("Chassis Speed & Motion Actions", fontsize=13)
    ax.set_xlabel("Step")
    ax.set_ylabel("Speed (m/s)")

    speeds = [t["speed"] for t in traj]
    motions = [t["motion"] for t in traj]
    steps_idx = list(range(len(speeds)))

    ax.plot(steps_idx, speeds, color="#7f8c8d", linewidth=0.8, alpha=0.5, zorder=1)

    for m_idx in [MOTION_ACCEL, MOTION_KEEP, MOTION_DECEL]:
        mask = [i for i, m in enumerate(motions) if m == m_idx]
        if mask:
            ax.scatter(
                mask, [speeds[i] for i in mask],
                c=MOTION_COLORS[m_idx], s=12, alpha=0.8,
                label=MOTION_NAMES[m_idx], zorder=3,
            )

    ax.axhline(y=cfg.v_default, color="#3498db", linestyle=":", alpha=0.5,
               label=f"v_default ({cfg.v_default})")
    ax.axhline(y=cfg.v_max_robot, color="#2ecc71", linestyle="--", alpha=0.5,
               label=f"v_max ({cfg.v_max_robot})")
    ax.axhline(y=cfg.v_min_robot, color="#e67e22", linestyle="--", alpha=0.5,
               label=f"v_min ({cfg.v_min_robot})")

    ax.set_ylim(-0.05, cfg.v_max_robot + 0.15)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.2)


def _draw_motion_distribution(ax, data: dict):
    """[子图4] 运动动作分布"""
    traj = data["trajectory"]
    ax.set_title("Motion Action Distribution", fontsize=13)

    motions = [t["motion"] for t in traj]
    counts = {m: 0 for m in [MOTION_ACCEL, MOTION_KEEP, MOTION_DECEL]}
    for m in motions:
        if m in counts:
            counts[m] += 1
    total_steps = max(len(motions), 1)

    labels = [MOTION_NAMES[k] for k in counts]
    values = [counts[k] for k in counts]
    colors = [MOTION_COLORS[k] for k in counts]

    bars = ax.bar(labels, values, color=colors, edgecolor="black", alpha=0.85)
    for bar, v in zip(bars, values):
        pct = v / total_steps * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{v}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=10)

    ax.set_ylabel("Count")
    ax.set_xlabel("Motion Action")
    ax.grid(True, axis="y", alpha=0.2)


def plot_best_episode(data: dict, output_dir: str, baseline_name: str):
    """可视化最佳回合: 杂草分布+轨迹 / 温度 / 速度 / 运动分布

    生成：
      1. 一张 2×2 的合成图 (best_episode_{name}.png)
      2. 一个以"模型_时间戳"命名的子文件夹，内含四张单独的子图 PNG
    """
    cfg = EnvConfig()
    safe_name = baseline_name.replace("+", "_").replace(" ", "_").lower()
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.suptitle(
        f"Best Episode — {baseline_name}  "
        f"(reward={data['reward']:.2f}, hit_rate={data['hit_rate']:.1%})",
        fontsize=14, fontweight="bold",
    )
    _draw_weed_distribution(axes[0, 0], data, cfg)
    _draw_temperature(axes[0, 1], data, cfg)
    _draw_speed(axes[1, 0], data, cfg)
    _draw_motion_distribution(axes[1, 1], data)

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"best_episode_{safe_name}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Episode visualization saved: {save_path}")
    plt.close(fig)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    subplot_dir = os.path.join(output_dir, f"{safe_name}_{timestamp}")
    os.makedirs(subplot_dir, exist_ok=True)

    subplot_specs = [
        ("01_weed_distribution",   _draw_weed_distribution,   (data, cfg)),
        ("02_temperature",         _draw_temperature,         (data, cfg)),
        ("03_speed",               _draw_speed,               (data, cfg)),
        ("04_motion_distribution", _draw_motion_distribution, (data,)),
    ]

    for sub_name, draw_fn, draw_args in subplot_specs:
        sub_fig, sub_ax = plt.subplots(figsize=(8, 7))
        draw_fn(sub_ax, *draw_args)
        sub_fig.tight_layout()
        sub_path = os.path.join(subplot_dir, f"{sub_name}.png")
        sub_fig.savefig(sub_path, dpi=150)
        plt.close(sub_fig)

    print(f"  Individual subplots saved: {subplot_dir}")


def plot_comparison(results_list: list, output_dir: str):
    """多基线横向对比柱状图"""
    if len(results_list) < 2:
        return

    names = [r["name"] for r in results_list]
    metrics = {
        "Composite Score": [r["composite_score"] for r in results_list],
        "W-Hit Rate (%)": [r["avg_w_hit_rate"] * 100 for r in results_list],
        "Temp Safety": [r["temp_safety"] for r in results_list],
        "Step Eff.": [r["step_efficiency"] for r in results_list],
        "Time Eff.": [r["time_efficiency"] for r in results_list],
        "Avg Reward": [r["avg_reward"] for r in results_list],
    }

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Baseline Comparison", fontsize=16, fontweight="bold")

    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6"]
    bar_colors = colors[:len(names)]

    for idx, (metric_name, values) in enumerate(metrics.items()):
        ax = axes[idx // 3, idx % 3]
        bars = ax.bar(names, values, color=bar_colors, edgecolor="black", alpha=0.85)
        ax.set_title(metric_name, fontsize=13)
        ax.grid(True, axis="y", alpha=0.2)

        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{v:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.tight_layout()
    save_path = os.path.join(output_dir, "baseline_comparison.png")
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\n  Comparison chart saved: {save_path}")
    plt.close()


# ══════════════════════════════════════════════════════════════
# CropAndWeed 密度分组评估
# ══════════════════════════════════════════════════════════════

def _resolve_cnw_sessions_grouped(density_arg: str) -> dict:
    """将 --cnw-density 解析为按密度分组的 session 字典。"""
    key = density_arg.strip().lower()
    if key == "all":
        levels = ["low", "medium", "high"]
    elif key in ("low", "medium", "high"):
        levels = [key]
    else:
        raise ValueError(f"Invalid --cnw-density value: {density_arg!r}")
    return {level: load_density_sessions(level) for level in levels}


def _aggregate_results(results_list: list) -> dict:
    """把多次 evaluate_baseline 的结果聚合成一个汇总 dict。"""
    if len(results_list) == 1:
        return results_list[0]

    EPS = 1e-6

    all_rewards = []
    all_max_temps = []
    all_mean_temps = []
    all_speeds = []
    all_spot_dist = []
    all_thermal_integrals = []
    weighted_miss_ratios = []
    move_effs = []
    weighted_move_effs = []
    tie_effs = []
    per_w_hit = []

    for r in results_list:
        all_rewards.extend(r.get("all_rewards", []))
        all_max_temps.extend(r.get("all_max_temps", []))
        all_mean_temps.extend(r.get("all_mean_temps", []))
        all_speeds.extend(r.get("all_speeds", []))
        all_spot_dist.extend(r.get("all_spot_dist", []))
        all_thermal_integrals.extend(r.get("all_thermal_integrals", []))
        weighted_miss_ratios.extend(r.get("weighted_miss_ratios", []))
        move_effs.extend(r.get("move_effs", []))
        weighted_move_effs.extend(r.get("weighted_move_effs", []))
        tie_effs.extend(r.get("tie_effs", []))
        per_w_hit.extend(r.get("per_w_hit", []))

    avg_reward = float(np.mean(all_rewards)) if all_rewards else 0.0
    avg_w_hit_rate = float(np.mean(per_w_hit)) if per_w_hit else 0.0
    avg_max_temp = float(np.mean(all_max_temps)) if all_max_temps else 0.0
    avg_mean_temp = float(np.mean(all_mean_temps)) if all_mean_temps else 0.0
    avg_speed = float(np.mean(all_speeds)) if all_speeds else 0.0

    composite_score = float(np.mean([r["composite_score"] for r in results_list]))
    avg_hit_rate = float(np.mean([r["avg_hit_rate"] for r in results_list]))
    avg_destroyed = float(np.mean([r["avg_destroyed"] for r in results_list]))
    avg_missed = float(np.mean([r["avg_missed"] for r in results_list]))
    avg_steps = float(np.mean([r["avg_steps"] for r in results_list]))
    avg_time = float(np.mean([r["avg_time"] for r in results_list]))
    temp_safety = float(np.mean([r["temp_safety"] for r in results_list]))
    step_efficiency = float(np.mean([r["step_efficiency"] for r in results_list]))
    time_efficiency = float(np.mean([r["time_efficiency"] for r in results_list]))
    thermal_integral_eff = float(np.mean([r["thermal_integral_eff"] for r in results_list]))
    weighted_miss_ratio = float(np.mean([r["weighted_miss_ratio"] for r in results_list]))
    move_efficiency = float(np.mean([r["move_efficiency"] for r in results_list]))
    weighted_move_efficiency = float(np.mean([r["weighted_move_efficiency"] for r in results_list]))

    best_ep = None
    best_r = -np.inf
    for r in results_list:
        ep = r.get("best_episode_data")
        if ep and ep["reward"] > best_r:
            best_r = ep["reward"]
            best_ep = ep

    base = dict(results_list[0])
    base.update({
        "composite_score": composite_score,
        "avg_reward": avg_reward,
        "avg_hit_rate": avg_hit_rate,
        "avg_w_hit_rate": avg_w_hit_rate,
        "avg_destroyed": avg_destroyed,
        "avg_missed": avg_missed,
        "avg_steps": avg_steps,
        "avg_time": avg_time,
        "avg_max_temp": avg_max_temp,
        "avg_mean_temp": avg_mean_temp,
        "avg_speed": avg_speed,
        "temp_safety": temp_safety,
        "step_efficiency": step_efficiency,
        "time_efficiency": time_efficiency,
        "thermal_integral_eff": thermal_integral_eff,
        "weighted_miss_ratio": weighted_miss_ratio,
        "move_efficiency": move_efficiency,
        "weighted_move_efficiency": weighted_move_efficiency,
        "best_episode_data": best_ep,
        "all_rewards": all_rewards,
        "all_max_temps": all_max_temps,
        "all_mean_temps": all_mean_temps,
        "all_speeds": all_speeds,
        "all_thermal_integrals": all_thermal_integrals,
        "weighted_miss_ratios": weighted_miss_ratios,
        "all_spot_dist": all_spot_dist,
        "move_effs": move_effs,
        "weighted_move_effs": weighted_move_effs,
        "tie_effs": tie_effs,
        "per_w_hit": per_w_hit,
    })
    return base


def _print_density_table(policy_name: str, density_results: dict) -> None:
    """打印单个策略的密度分组对比表。"""
    print(f"\n{'═' * 110}")
    print(f"  Density Sensitivity — {policy_name}")
    print(f"{'═' * 110}")
    print(
        f"  {'Density':<12s} {'Sess':>5s} {'Hit%':>6s} {'W-Hit%':>7s} "
        f"{'Reward':>8s} {'Score':>6s} {'Time':>7s} {'Temp':>7s} "
        f"{'MoveEff':>8s} {'W-MoveEff':>10s} {'TIE':>8s}"
    )
    print(f"  {'─' * 116}")
    for level in ["low", "medium", "high"]:
        if level not in density_results:
            continue
        r = density_results[level]
        if r is None:
            lo, hi = DENSITY_RANGES[level]
            print(f"  {level.upper():5s} {lo}-{hi:<6d}  —     —      —       —        —      —       —        —        —        —")
            continue
        lo, hi = DENSITY_RANGES[level]
        n_sess = r.get("_n_sessions", 0)
        label = f"{level.upper():5s} {lo}-{hi}"
        print(
            f"  {label:<12s} {n_sess:>5d} "
            f"{r['avg_hit_rate']:>5.1%} {r['avg_w_hit_rate']:>6.1%} "
            f"{r['avg_reward']:>8.2f} {r['composite_score']:>6.1f} "
            f"{r['avg_time']:>6.1f}s {r['avg_max_temp']:>6.1f}C "
            f"{r['move_efficiency']:>7.2f}w/m {r['weighted_move_efficiency']:>9.2f}w/m {r['thermal_integral_eff']:>7.4f}"
        )
    print(f"  {'═' * 104}")


# ══════════════════════════════════════════════════════════════
# 主函数
# ══════════════════════════════════════════════════════════════

def main():
    args = parse_args()

    # ── list 模式: 仅打印 session 级密度分组预览 ──────────────
    if args.cnw_density == "list":
        bbox_dir = args.cnw_bbox_dir or ""
        groups = classify_sessions_by_density(bbox_dir)
        print("\nCropAndWeed Session Density Classification (by full-session weed count)")
        print("=" * 60)
        for level in ["low", "medium", "high"]:
            lo, hi = DENSITY_RANGES[level]
            sessions = groups[level]
            print(f"\n  {level.upper()} ({lo}-{hi} weeds): {len(sessions)} sessions")
            for name, count in sessions:
                print(f"    {name:15s}  {count:3d} weeds")
        total = sum(len(v) for v in groups.values())
        print(f"\n  Total classified: {total} sessions")
        print("=" * 60)
        return

    if args.cnw_session and args.cnw_density:
        raise ValueError("--cnw-session 与 --cnw-density 不能同时指定")

    cfg = EnvConfig()
    if args.time_budget is not None:
        cfg.time_budget = args.time_budget
    if args.num_weeds_min is not None:
        cfg.num_weeds_min = args.num_weeds_min
    if args.num_weeds_max is not None:
        cfg.num_weeds_max = args.num_weeds_max
    if args.num_weeds_min is not None and args.num_weeds_max is not None:
        cfg.num_weeds = int(round((args.num_weeds_min + args.num_weeds_max) / 2))
    if args.sparse_ratio is not None:
        cfg.sparse_ratio = args.sparse_ratio
    if args.cluster_ratio is not None:
        cfg.cluster_ratio = args.cluster_ratio
    if args.band_ratio is not None:
        cfg.band_ratio = args.band_ratio
    ratio_sum = cfg.sparse_ratio + cfg.cluster_ratio + cfg.band_ratio
    if abs(ratio_sum - 1.0) > 1e-9:
        raise ValueError(f"sparse_ratio + cluster_ratio + band_ratio must equal 1.0, got {ratio_sum}")
    if args.cnw_bbox_dir:
        cfg.cnw_bbox_dir = args.cnw_bbox_dir

    args.output_dir = str(resolve_output_path(args.output_dir))
    os.makedirs(args.output_dir, exist_ok=True)

    density_groups = None
    multi_session = False
    if args.cnw_density:
        density_groups = _resolve_cnw_sessions_grouped(args.cnw_density)
        multi_session = True
        total_sessions = sum(len(v) for v in density_groups.values())
        print(f"CnW density mode: {args.cnw_density}")
        for level, sessions in density_groups.items():
            lo, hi = DENSITY_RANGES[level]
            print(f"  {level.upper()} ({lo}-{hi}): {len(sessions)} sessions")
        print(f"Total sessions: {total_sessions}")
    elif args.cnw_session:
        cfg.cnw_session = args.cnw_session
        print(f"CnW session: {cfg.cnw_session}")

    if args.baseline == "all":
        baselines_to_run = get_baseline_names()
    else:
        baselines_to_run = [args.baseline]

    results_list = []

    for bl_name in baselines_to_run:
        if multi_session:
            density_results = {}
            all_session_results = []
            global_idx = 0
            total_sessions = sum(len(v) for v in density_groups.values())

            for level, sessions in density_groups.items():
                lo, hi = DENSITY_RANGES[level]
                print(f"\n  ── {bl_name} @ {level.upper()} ({lo}-{hi}) ── {len(sessions)} sessions")
                level_results = []
                for session_name in sessions:
                    global_idx += 1
                    print(f"  [{global_idx:3d}/{total_sessions}] {session_name} ...", end=" ", flush=True)
                    try:
                        sess_cfg = EnvConfig()
                        if args.time_budget is not None:
                            sess_cfg.time_budget = args.time_budget
                        if args.num_weeds_min is not None:
                            sess_cfg.num_weeds_min = args.num_weeds_min
                        if args.num_weeds_max is not None:
                            sess_cfg.num_weeds_max = args.num_weeds_max
                        if args.num_weeds_min is not None and args.num_weeds_max is not None:
                            sess_cfg.num_weeds = int(round((args.num_weeds_min + args.num_weeds_max) / 2))
                        if args.sparse_ratio is not None:
                            sess_cfg.sparse_ratio = args.sparse_ratio
                        if args.cluster_ratio is not None:
                            sess_cfg.cluster_ratio = args.cluster_ratio
                        if args.band_ratio is not None:
                            sess_cfg.band_ratio = args.band_ratio
                        if args.cnw_bbox_dir:
                            sess_cfg.cnw_bbox_dir = args.cnw_bbox_dir
                        sess_cfg.cnw_session = session_name
                        policy = create_baseline(bl_name, cfg=sess_cfg)
                        r = evaluate_baseline(
                            policy, sess_cfg,
                            episodes=args.episodes,
                            seed=args.seed,
                            verbose=False,
                            align_scene=args.align_scene,
                            plot_episode=args.plot_episode,
                        )
                        level_results.append(r)
                        print("OK")
                    except Exception as e:
                        print(f"ERROR: {e}")
                if level_results:
                    agg = _aggregate_results(level_results)
                    agg["_n_sessions"] = len(level_results)
                    density_results[level] = agg
                    all_session_results.extend(level_results)

            _print_density_table(bl_name, density_results)

            if all_session_results:
                result = _aggregate_results(all_session_results)
                result["per_density"] = {
                    level: _summarize_result(density_result)
                    for level, density_result in density_results.items()
                }
            else:
                continue
        else:
            policy = create_baseline(bl_name, cfg=cfg)
            result = evaluate_baseline(
                policy, cfg,
                episodes=args.episodes,
                seed=args.seed,
                verbose=True,
                align_scene=args.align_scene,
                plot_episode=args.plot_episode,
            )
        results_list.append(result)

        if args.plot and result["best_episode_data"] is not None:
            plot_best_episode(
                result["best_episode_data"],
                args.output_dir,
                result["name"],
            )

    if args.plot and len(results_list) > 1:
        plot_comparison(results_list, args.output_dir)

    if len(results_list) > 1:
        print(f"\n{'='*80}")
        print(f"  Baseline Comparison Summary")
        if multi_session:
            total_sessions = sum(len(v) for v in density_groups.values())
            print(f"  (Aggregated over {total_sessions} CnW sessions)")
        print(f"{'='*110}")
        print(f"  {'Baseline':<20s} {'Score':>8s} {'Hit%':>6s} {'W-Hit%':>8s} {'Reward':>8s} "
              f"{'Steps':>8s} {'Time':>8s} {'MaxT':>8s} {'MoveEff':>8s} {'W-MoveEff':>10s} {'TIE':>8s}")
        print(f"  {'-'*20} {'-'*8} {'-'*6} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*8}")
        for r in results_list:
            print(f"  {r['name']:<20s} {r['composite_score']:8.1f} "
                  f"{r['avg_hit_rate']*100:5.1f}% {r['avg_w_hit_rate']*100:7.1f}% {r['avg_reward']:8.2f} "
                  f"{r['avg_steps']:8.1f} {r['avg_time']:8.2f} {r['avg_max_temp']:8.1f} "
                  f"{r['move_efficiency']:7.2f}w/m {r['weighted_move_efficiency']:9.2f}w/m {r['thermal_integral_eff']:7.4f}")
        print(f"{'='*110}")

    if results_list:
        _save_results_json(results_list, args.output_dir, args)


def parse_args():
    parser = argparse.ArgumentParser(description="启发式基线评估 (Tianshou 仓库独立版)")
    baseline_choices = get_baseline_names() + ["all"]
    parser.add_argument(
        "--baseline", type=str, default="all",
        choices=baseline_choices,
        help=f"评估对象。默认: all; 可选: {', '.join(baseline_choices)}"
    )
    parser.add_argument("--episodes", type=int, default=10, help="评估回合数 (默认: 10)")
    parser.add_argument("--seed", type=int, default=123, help="随机种子 (默认: 123)")
    parser.add_argument("--plot", action="store_true", default=True,
                        help="生成可视化图表 (默认: True)")
    parser.add_argument("--no-plot", action="store_false", dest="plot",
                        help="不生成可视化图表")
    parser.add_argument("--output-dir", type=str, default="baseline_results",
                        help="所有结果输出目录 (图表 + JSON, JSON 保留 3 位小数). 默认: baseline_results")
    parser.add_argument("--time-budget", type=float, default=None,
                        help="Episode 时间预算上限 (s), 覆盖 config 默认值")
    parser.add_argument("--num-weeds-min", type=int, default=None,
                        help="合成环境每回合最少杂草数; 不影响 CropAndWeed session")
    parser.add_argument("--num-weeds-max", type=int, default=None,
                        help="合成环境每回合最多杂草数; 不影响 CropAndWeed session")
    parser.add_argument("--sparse-ratio", type=float, default=None,
                        help="合成环境 sparse 分布占比")
    parser.add_argument("--cluster-ratio", type=float, default=None,
                        help="合成环境 cluster 分布占比")
    parser.add_argument("--band-ratio", type=float, default=None,
                        help="合成环境 band 分布占比")
    parser.add_argument("--cnw-session", type=str, default=None,
                        help="CropAndWeed session 名称 (如 ave-0037)")
    parser.add_argument(
        "--cnw-bbox-dir", type=str,
        default=os.environ.get("CNW_BBOX_DIR", ""),
        help="CropAndWeed bbox CSV 目录. 也可通过 CNW_BBOX_DIR 环境变量提供",
    )
    parser.add_argument("--cnw-density", type=str, default=None,
                        choices=["low", "medium", "high", "all", "list"],
                        help="按密度等级评估; 与 --cnw-session 互斥")
    parser.add_argument("--align-scene", action="store_true", default=False,
                        help="每回合用 seed+ep_idx 重置, 保证跨脚本同 episode 索引场景一致")
    parser.add_argument("--plot-episode", type=int, default=None,
                        help="指定画第 N (0-based) 个 episode 的轨迹; 未设置则仍画 best")
    return parser.parse_args()


if __name__ == "__main__":
    main()
