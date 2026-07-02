"""Smoke test: all three heuristic policies complete short episodes."""
from __future__ import annotations

import math

from laserenv import EnvConfig, LaserWeedingEnv
from laserenv.heuristics import create_baseline, get_baseline_names


def _run_one_episode(policy, env) -> dict:
    obs, info = env.reset()
    policy.reset()
    done = False
    ep_reward = 0.0
    steps = 0
    while not done:
        action = policy.select_action(env)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        ep_reward += reward
        steps += 1
    return {
        "reward": ep_reward,
        "steps": steps,
        "hit_rate": info.get("hit_rate", 0.0),
        "max_temp": info.get("temperature", 0.0),
    }


def test_all_heuristics_finish_two_episodes() -> None:
    names = get_baseline_names()
    assert set(names) == {"nearest", "density", "edf_motion"}, names

    cfg = EnvConfig()
    for name in names:
        env = LaserWeedingEnv(cfg=cfg, seed=42)
        policy = create_baseline(name, cfg=cfg)

        for ep_idx in range(2):
            result = _run_one_episode(policy, env)
            # episode must progress past step 0 and produce a finite hit rate
            assert result["steps"] > 0, f"{name} ep{ep_idx} made no steps"
            assert math.isfinite(result["reward"]), f"{name} ep{ep_idx} reward not finite"
            assert 0.0 <= result["hit_rate"] <= 1.0, (
                f"{name} ep{ep_idx} hit_rate out of [0,1]: {result['hit_rate']}"
            )
