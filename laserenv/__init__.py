"""Laser weeding environment vendored from the retired upstream SB3 repo.

After decoupling, this package owns:
- EnvConfig (laserenv.config)
- LaserWeedingEnv, action_masks, MOTION_* constants (laserenv.env)
- Weed, generate_weeds (laserenv.weed_generator)
- CropAndWeed loaders (laserenv.cnw_weed_loader)
"""
from .config import EnvConfig
from .env import (
    LaserWeedingEnv,
    MOTION_ACCEL,
    MOTION_KEEP,
    MOTION_DECEL,
)
from .env_nomotion import LaserWeedingEnvNoMotion
from .weed_generator import Weed, generate_weeds

__all__ = [
    "EnvConfig",
    "LaserWeedingEnv",
    "LaserWeedingEnvNoMotion",
    "MOTION_ACCEL",
    "MOTION_KEEP",
    "MOTION_DECEL",
    "Weed",
    "generate_weeds",
]
