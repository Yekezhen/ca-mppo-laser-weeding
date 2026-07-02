from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np
from gymnasium import spaces

from .config import EnvConfig
from .env import LaserWeedingEnv, MOTION_KEEP


class LaserWeedingEnvNoMotion(LaserWeedingEnv):
    """LaserWeedingEnv variant with task-only actions and fixed KEEP motion."""

    def __init__(self, cfg: Optional[EnvConfig] = None, seed: Optional[int] = None):
        cfg = dataclasses.replace(cfg or EnvConfig(), motion_dim=1)
        super().__init__(cfg=cfg, seed=seed)
        self.action_space = spaces.Discrete(self.cfg.task_dim)

    def action_masks(self) -> np.ndarray:
        return self._task_mask().astype(np.int8)

    def _decode_action(self, flat_action: int) -> tuple[int, int]:
        return MOTION_KEEP, int(flat_action)

    def _motion_mask(self) -> np.ndarray:
        return np.ones(1, dtype=np.int8)
