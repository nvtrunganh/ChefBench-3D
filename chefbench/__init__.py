"""ChefBench 3D: Pure-JAX High-Throughput Visual-Based Long-Horizon 3D Culinary RL Benchmark."""

from __future__ import annotations

import gymnasium as gym
from gymnasium.envs.registration import register

from .config import (
    Action,
    FIXED_CAMERA_EYE,
    FIXED_CAMERA_FOV,
    FIXED_CAMERA_TARGET,
    SimConfig,
    compute_camera_fov,
)
from .env import ChefBenchEnv
from .jax_backend import (
    ALL_DISH_IDS,
    ChefBenchJaxEnv,
    DISH_IDS,
    DISH_TO_IDX,
    JaxKitchenState,
    JaxSimParams,
)
from .recipes import BASE_INGREDIENTS, RECIPES, TASTING_MENU_COURSES
from .video import save_mp4

if "ChefBench3D-v0" not in gym.registry:
    register(
        id="ChefBench3D-v0",
        entry_point="chefbench.env:ChefBenchEnv",
    )

__all__ = [
    "ALL_DISH_IDS",
    "Action",
    "BASE_INGREDIENTS",
    "ChefBenchEnv",
    "ChefBenchJaxEnv",
    "DISH_IDS",
    "DISH_TO_IDX",
    "FIXED_CAMERA_EYE",
    "FIXED_CAMERA_FOV",
    "FIXED_CAMERA_TARGET",
    "JaxKitchenState",
    "JaxSimParams",
    "RECIPES",
    "SimConfig",
    "TASTING_MENU_COURSES",
    "compute_camera_fov",
    "save_mp4",
]
