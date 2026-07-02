"""Metric aggregation ported from the upstream evaluate.py implementation."""

from __future__ import annotations

import numpy as np


EPS = 1e-6


def aggregate_episodes(episodes: list) -> dict:
    if not episodes:
        return {}
    n = len(episodes)

    move_effs = [
        e["destroyed"] / max(e["spot_dist"], EPS) if e["spot_dist"] >= EPS else 0.0
        for e in episodes
    ]
    weighted_move_effs = [
        (e.get("total_weight", 0.0) - e.get("missed_weight", 0.0))
        / max(e["spot_dist"], EPS) if e["spot_dist"] >= EPS else 0.0
        for e in episodes
    ]
    tie_effs = [
        e["destroyed"] / max(e["thermal_integral"], EPS)
        if e["thermal_integral"] >= EPS else 0.0
        for e in episodes
    ]

    return {
        "n_episodes": n,
        "avg_weeds": float(np.mean([e["total_weeds"] for e in episodes])),
        "avg_hit": float(np.mean([e["hit_rate"] for e in episodes])),
        "avg_w_hit": float(np.mean([e["w_hit"] for e in episodes])),
        "avg_reward": float(np.mean([e["reward"] for e in episodes])),
        "avg_score": float(np.mean([e["score"] for e in episodes])),
        "avg_time": float(np.mean([e["time"] for e in episodes])),
        "avg_max_temp": float(np.mean([e["max_temp"] for e in episodes])),
        "avg_mean_temp": float(np.mean([e["mean_temp"] for e in episodes])),
        "move_eff": float(np.mean(move_effs)),
        "weighted_move_eff": float(np.mean(weighted_move_effs)),
        "tie": float(np.mean(tie_effs)),
        "avg_speed": float(np.mean([e.get("avg_speed", 0.0) for e in episodes])),
        "avg_overheat_rate": float(np.mean([e.get("overheated", 0.0) for e in episodes])),
        "avg_temp_safety": float(np.mean([e.get("temp_safety", 0.0) for e in episodes])),
        "avg_step_eff": float(np.mean([e.get("step_eff", 0.0) for e in episodes])),
        "avg_time_eff": float(np.mean([e.get("time_eff", 0.0) for e in episodes])),
    }
