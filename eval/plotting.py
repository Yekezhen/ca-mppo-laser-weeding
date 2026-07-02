"""Plotting helpers ported from upstream evaluate.py.

The drawing primitives and best-episode / statistics layout are kept
byte-for-byte compatible with upstream so the figure style matches
CA-MPPO baselines in the paper.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from laserenv import MOTION_ACCEL, MOTION_KEEP, MOTION_DECEL


MOTION_NAMES = {MOTION_ACCEL: "ACCEL", MOTION_KEEP: "KEEP", MOTION_DECEL: "DECEL"}
MOTION_COLORS = {MOTION_ACCEL: "#2ecc71", MOTION_KEEP: "#3498db", MOTION_DECEL: "#e67e22"}

DISPLAY_NAMES = {
    "dqn": "MaskedDQN",
    "a2c": "MaskedA2C",
    "ppo": "MaskedPPO",
    "ca_mppo": "CA-MPPO",
    "set_attn_mppo": "Set/Self-Attn.",
}


def get_algo_display_name(algo_name: str) -> str:
    return DISPLAY_NAMES.get(algo_name, algo_name)


def _draw_weed_distribution(ax, data, cfg, traj):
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
    wy = [p[1] for p in data["weed_positions"]]
    weights = [p[2] for p in data["weed_positions"]]
    sizes = [w * 10 for w in weights]
    ax.scatter(wx, wy, s=sizes, c="green", alpha=0.6, label="Weeds", zorder=3)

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


def _draw_temperature(ax, traj, cfg):
    ax.set_title("Laser Temperature Over Time", fontsize=13)
    ax.set_xlabel("Step")
    ax.set_ylabel("Temperature (°C)")

    temps = [t["temp"] for t in traj]
    ax.plot(temps, "b-", linewidth=1.2, label="Temperature")
    ax.axhline(y=cfg.t_warn, color="orange", linestyle="--", label=f"Warning ({cfg.t_warn}°C)")
    ax.axhline(y=cfg.t_max, color="red", linestyle="--", label=f"Overheat ({cfg.t_max}°C)")
    ax.axhline(y=cfg.t_ambient, color="green", linestyle=":", alpha=0.5, label=f"Ambient ({cfg.t_ambient}°C)")
    ax.set_ylim(cfg.t_ambient - 5, cfg.t_max + 10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)


def _draw_speed_motion(ax, traj, cfg):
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


def _draw_motion_distribution(ax, traj):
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


def plot_episode(data: dict, output_dir: str, algo_name: str, cfg) -> None:
    """Save best-episode visualisation: combined 2x2 + per-subplot PNGs."""
    traj = data["trajectory"]
    display_name = get_algo_display_name(algo_name)
    title_str = (
        f"Best Episode — {display_name}  "
        f"(reward={data['reward']:.2f}, hit_rate={data['hit_rate']:.1%})"
    )

    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.suptitle(title_str, fontsize=14, fontweight="bold")
    _draw_weed_distribution(axes[0, 0], data, cfg, traj)
    _draw_temperature(axes[0, 1], traj, cfg)
    _draw_speed_motion(axes[1, 0], traj, cfg)
    _draw_motion_distribution(axes[1, 1], traj)
    plt.tight_layout()
    combined_path = os.path.join(output_dir, "best_episode.png")
    plt.savefig(combined_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nEpisode visualization saved: {combined_path}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sub_dir = os.path.join(output_dir, f"{display_name}_{timestamp}")
    os.makedirs(sub_dir, exist_ok=True)

    subplot_configs = [
        ("weed_distribution.png", _draw_weed_distribution, (data, cfg, traj)),
        ("temperature.png",       _draw_temperature,       (traj, cfg)),
        ("speed_motion.png",      _draw_speed_motion,      (traj, cfg)),
        ("motion_distribution.png", _draw_motion_distribution, (traj,)),
    ]
    for filename, draw_fn, draw_args in subplot_configs:
        fig_sub, ax_sub = plt.subplots(figsize=(8, 7))
        draw_fn(ax_sub, *draw_args)
        fig_sub.tight_layout()
        fig_sub.savefig(os.path.join(sub_dir, filename), dpi=150)
        plt.close(fig_sub)

    print(f"Individual subplot PNGs saved: {sub_dir}")


def plot_statistics(
    rewards,
    hit_rates,
    max_temps,
    weighted_miss_ratios,
    spot_dist,
    move_effs,
    output_dir: str,
    algo_name: str,
) -> None:
    """Save evaluation statistics figure (eval_statistics.png)."""
    os.makedirs(output_dir, exist_ok=True)
    display_name = get_algo_display_name(algo_name)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Evaluation Statistics - {display_name}", fontsize=14, fontweight="bold")

    axes[0, 0].hist(rewards, bins=15, color="steelblue", edgecolor="black", alpha=0.8)
    axes[0, 0].set_title("Episode Reward Distribution")
    axes[0, 0].set_xlabel("Total Reward")
    axes[0, 0].set_ylabel("Frequency")
    axes[0, 0].axvline(np.mean(rewards), color="red", linestyle="--", label=f"mean={np.mean(rewards):.2f}")
    axes[0, 0].legend()

    axes[0, 1].hist(hit_rates, bins=15, color="seagreen", edgecolor="black", alpha=0.8)
    axes[0, 1].set_title("Hit Rate Distribution")
    axes[0, 1].set_xlabel("Hit Rate")
    axes[0, 1].set_ylabel("Frequency")
    axes[0, 1].axvline(np.mean(hit_rates), color="red", linestyle="--", label=f"mean={np.mean(hit_rates):.1%}")
    axes[0, 1].legend()

    axes[0, 2].hist(max_temps, bins=15, color="coral", edgecolor="black", alpha=0.8)
    axes[0, 2].set_title("Max Temperature Distribution")
    axes[0, 2].set_xlabel("Max Temperature (degC)")
    axes[0, 2].set_ylabel("Frequency")
    axes[0, 2].axvline(np.mean(max_temps), color="red", linestyle="--", label=f"mean={np.mean(max_temps):.1f}degC")
    axes[0, 2].legend()

    axes[1, 0].hist(weighted_miss_ratios, bins=15, color="mediumpurple", edgecolor="black", alpha=0.8)
    axes[1, 0].set_title("Weighted Miss Ratio Distribution")
    axes[1, 0].set_xlabel("Weighted Miss Ratio")
    axes[1, 0].set_ylabel("Frequency")
    axes[1, 0].axvline(np.mean(weighted_miss_ratios), color="red", linestyle="--", label=f"mean={np.mean(weighted_miss_ratios):.1%}")
    axes[1, 0].legend()

    axes[1, 1].hist(spot_dist, bins=15, color="goldenrod", edgecolor="black", alpha=0.8)
    axes[1, 1].set_title("Laser Spot Travel Distance Distribution")
    axes[1, 1].set_xlabel("Travel Distance (m)")
    axes[1, 1].set_ylabel("Frequency")
    axes[1, 1].axvline(np.mean(spot_dist), color="red", linestyle="--", label=f"mean={np.mean(spot_dist):.2f}m")
    axes[1, 1].legend()

    axes[1, 2].hist(move_effs, bins=15, color="teal", edgecolor="black", alpha=0.8)
    axes[1, 2].set_title("Move Efficiency Distribution")
    axes[1, 2].set_xlabel("Weeds / m")
    axes[1, 2].set_ylabel("Frequency")
    axes[1, 2].axvline(np.mean(move_effs), color="red", linestyle="--", label=f"mean={np.mean(move_effs):.2f}")
    axes[1, 2].legend()

    plt.tight_layout()
    stats_path = os.path.join(output_dir, "eval_statistics.png")
    plt.savefig(stats_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Statistics figure saved: {stats_path}")
