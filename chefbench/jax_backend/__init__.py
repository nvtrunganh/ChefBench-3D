"""Pure-JAX backend for ChefBench-3D (Simulation + 4x4 SSAA RGB-D Impostor Renderer)."""

from __future__ import annotations

from .env_jax import ChefBenchJaxEnv
from .mesh_atlas import JaxRenderAtlas, get_render_atlas
from .renderer_jax import render_rgb_jax
from .sim_jax import reset_sim, step_sim
from .state import JaxKitchenState, JaxSimParams
from .tokens import ALL_DISH_IDS, DISH_IDS, DISH_TO_IDX, ID_TO_TOKEN, TOKEN_TO_ID

__all__ = [
    "ALL_DISH_IDS",
    "ChefBenchJaxEnv",
    "DISH_IDS",
    "DISH_TO_IDX",
    "ID_TO_TOKEN",
    "JaxKitchenState",
    "JaxRenderAtlas",
    "JaxSimParams",
    "TOKEN_TO_ID",
    "get_render_atlas",
    "render_rgb_jax",
    "reset_sim",
    "step_sim",
]
