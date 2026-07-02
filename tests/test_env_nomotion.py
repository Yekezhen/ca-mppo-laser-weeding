from __future__ import annotations

import dataclasses

from envs.env_factory import make_env
from laserenv import EnvConfig, LaserWeedingEnvNoMotion


def test_no_motion_env_uses_task_action_space() -> None:
    env = LaserWeedingEnvNoMotion(cfg=EnvConfig(), seed=42)
    try:
        assert env.cfg.motion_dim == 1
        assert env.action_space.n == env.cfg.task_dim
        obs, info = env.reset(seed=42)
        assert obs.shape[0] == env.cfg.total_obs_dim
        assert info["action_masks"].shape == (env.cfg.task_dim,)
        action = int(info["action_masks"].argmax())
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape[0] == env.cfg.total_obs_dim
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
    finally:
        env.close()


def test_make_env_no_motion_wrapper_strips_task_mask_tail() -> None:
    cfg = dataclasses.replace(EnvConfig(), motion_dim=1)
    env = make_env(cfg=cfg, seed=42, no_motion=True)
    try:
        obs, info = env.reset(seed=42)
        assert env.action_space.n == cfg.task_dim
        assert obs["mask"].shape == (cfg.task_dim,)
        expected_obs_dim = cfg.agent_obs_dim + cfg.n_max * cfg.weed_obs_dim
        assert obs["obs"].shape == (expected_obs_dim,)
        obs, reward, terminated, truncated, info = env.step(0)
        assert obs["mask"].shape == (cfg.task_dim,)
        assert obs["obs"].shape == (expected_obs_dim,)
    finally:
        env.close()
