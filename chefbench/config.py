"""Action space, configuration, and fixed camera constants for ChefBench 3D."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math

# Fixed top-down camera framing the 6x5 kitchen.
FIXED_CAMERA_EYE: tuple[float, float, float] = (0.0, 6.9, 4.7)
FIXED_CAMERA_TARGET: tuple[float, float, float] = (0.0, 0.35, 0.15)
FIXED_CAMERA_FOV: float = 38.0


class Action(IntEnum):
    """Discrete(15) action space for ChefBench 3D."""

    IDLE = 0
    MOVE_N = 1
    MOVE_NE = 2
    MOVE_E = 3
    MOVE_SE = 4
    MOVE_S = 5
    MOVE_SW = 6
    MOVE_W = 7
    MOVE_NW = 8
    INTERACT_0 = 9
    INTERACT_1 = 10
    INTERACT_2 = 11
    INTERACT_3 = 12
    WORK = 13
    TOGGLE_LID = 14


def compute_camera_fov(width: int, height: int, square_tight_crop: bool = True) -> float:
    """Compute vertical camera FOV (degrees) preserving full kitchen framing cleanly."""
    aspect = float(width) / max(float(height), 1.0)
    if aspect >= 1.70:
        return float(FIXED_CAMERA_FOV)
    target_aspect = 1.48 if square_tight_crop else (16.0 / 9.0)
    return float(
        math.degrees(2.0 * math.atan(math.tan(math.radians(FIXED_CAMERA_FOV) * 0.5) * (target_aspect / aspect)))
    )


@dataclass
class SimConfig:
    """Configuration for Pure-JAX ChefBenchJaxEnv and Gymnasium ChefBenchEnv."""

    dish_id: str = "beef_wellington"
    seed: int = 0
    dt: float = 1.0 / 15.0  # 15 Hz control step
    max_steps: int | None = None  # None -> per-recipe recommended_max_steps (5400 for tasting menu)
    hide_vessel_contents: bool = False  # Optional POMDP track: conceal closed pot/saucepan/oven contents
    auto_close_lid_on_cook: bool = True
    randomize_spawn: bool = True
    shift_handover: bool = False
    strict_plate_filter: bool = True
    obs_width: int = 256
    obs_height: int = 256
    obs_size: int | None = None  # If set (e.g. 256), overrides obs_width & obs_height with square size
    square_tight_crop: bool = True
    burn_grace_sec: float = 2.8
    move_speed: float = 4.0
    chef_radius: float = 0.30
    work_step_progress: float = 0.25  # 4 WORK ticks (0.27s) to chop/wash/knead
