from __future__ import annotations

from typing import Callable, Optional, Tuple

from laserenv import EnvConfig, LaserWeedingEnv, LaserWeedingEnvNoMotion

from .mask_wrapper import MaskObsWrapper


def make_env(
    cfg: Optional[EnvConfig] = None,
    seed: int = 0,
    *,
    no_motion: bool = False,
) -> MaskObsWrapper:
    cfg = cfg or EnvConfig()
    env_cls = LaserWeedingEnvNoMotion if no_motion else LaserWeedingEnv
    base_env = env_cls(cfg=cfg, seed=seed)
    return MaskObsWrapper(base_env)


def make_env_and_shapes(
    cfg: Optional[EnvConfig] = None,
    seed: int = 0,
    *,
    no_motion: bool = False,
) -> Tuple[MaskObsWrapper, tuple[int, ...], int]:
    env = make_env(cfg=cfg, seed=seed, no_motion=no_motion)
    state_shape = env.observation_space["obs"].shape
    action_shape = int(env.action_space.n)
    return env, state_shape, action_shape


def make_env_fn(
    cfg: Optional[EnvConfig] = None,
    seed: int = 0,
    *,
    no_motion: bool = False,
) -> Callable[[], MaskObsWrapper]:
    def _thunk() -> MaskObsWrapper:
        return make_env(cfg=cfg, seed=seed, no_motion=no_motion)

    return _thunk
