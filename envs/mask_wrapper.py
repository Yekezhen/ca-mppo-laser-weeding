from __future__ import annotations

from typing import Any, Dict, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class MaskObsWrapper(gym.Wrapper):
    """Expose upstream obs as {obs, mask} and strip the embedded soft mask tail."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        action_dim = int(env.action_space.n)
        self._action_dim = action_dim

        original_low = np.asarray(env.observation_space.low, dtype=np.float32)
        original_high = np.asarray(env.observation_space.high, dtype=np.float32)
        stripped_low = original_low[:-action_dim]
        stripped_high = original_high[:-action_dim]

        self.observation_space = spaces.Dict(
            {
                "obs": spaces.Box(
                    low=stripped_low,
                    high=stripped_high,
                    dtype=np.float32,
                ),
                "mask": spaces.Box(
                    low=0,
                    high=1,
                    shape=(action_dim,),
                    dtype=np.int8,
                ),
            }
        )

    def _get_mask(self, info: Dict[str, Any]) -> np.ndarray:
        mask = info.get("action_masks")
        if mask is None:
            mask = self.env.action_masks()
        return np.asarray(mask, dtype=np.int8)

    def _wrap(self, obs: np.ndarray, info: Dict[str, Any]) -> Dict[str, np.ndarray]:
        stripped_obs = np.asarray(obs, dtype=np.float32)[:-self._action_dim]
        return {
            "obs": stripped_obs,
            "mask": self._get_mask(info),
        }

    def reset(self, **kwargs: Any) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        return self._wrap(obs, info), info

    def step(self, action: int):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._wrap(obs, info), reward, terminated, truncated, info
