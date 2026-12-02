"""Thin Gymnasium API wrapper around the Pure-JAX ChefBench-3D environment."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import jax
import jax.numpy as jnp
import numpy as np

from .config import SimConfig
from .jax_backend.env_jax import ChefBenchJaxEnv
from .jax_backend.state import JaxKitchenState, JaxSimParams
from .jax_backend.tokens import (
    ALL_DISH_IDS,
    DISH_TO_IDX,
    METRIC_BURN,
    METRIC_CHOPS,
    METRIC_DIRTY_BLOCK,
    METRIC_DISHES_SERVED,
    METRIC_MILESTONES,
    METRIC_WASHES,
    METRIC_WRONG_SERVE,
)


def _build_info(state: JaxKitchenState) -> dict[str, Any]:
    dish_idx = int(state.dish_idx)
    c_idx = int(state.course_index)
    n_courses = int(state.num_courses)
    cur_course_idx = int(state.courses[min(c_idx, max(0, n_courses - 1))])
    m = np.asarray(state.metrics, dtype=np.int32)
    return {
        "success": bool(state.terminated),
        "dish_id": ALL_DISH_IDS[dish_idx],
        "current_course_dish_id": ALL_DISH_IDS[cur_course_idx],
        "course_index": c_idx,
        "total_courses": n_courses,
        "step_count": int(state.step_count),
        "hide_vessel_contents": bool(state.hide_vessel_contents),
        "metrics": {
            "burn_count": int(m[METRIC_BURN]),
            "dirty_block_count": int(m[METRIC_DIRTY_BLOCK]),
            "wrong_serve_count": int(m[METRIC_WRONG_SERVE]),
            "dishes_served": int(m[METRIC_DISHES_SERVED]),
            "washes_completed": int(m[METRIC_WASHES]),
            "chops_completed": int(m[METRIC_CHOPS]),
            "milestones_hit": int(m[METRIC_MILESTONES]),
        },
    }


class ChefBenchEnv(gym.Env):
    """Gymnasium API adapter over Pure-JAX `ChefBenchJaxEnv` (RGB visual observations only)."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 15}

    def __init__(
        self,
        config: SimConfig | None = None,
        render_mode: str | None = "rgb_array",
        *,
        dish_id: str | None = None,
        hide_vessel_contents: bool | None = None,
        randomize_spawn: bool | None = None,
        shift_handover: bool | None = None,
        strict_plate_filter: bool | None = None,
        max_steps: int | None = None,
        obs_size: int | None = None,
        obs_width: int | None = None,
        obs_height: int | None = None,
        square_tight_crop: bool | None = None,
    ) -> None:
        super().__init__()
        cfg = replace(config) if config is not None else SimConfig()
        if dish_id is not None:
            cfg.dish_id = dish_id
        if hide_vessel_contents is not None:
            cfg.hide_vessel_contents = bool(hide_vessel_contents)
        if randomize_spawn is not None:
            cfg.randomize_spawn = bool(randomize_spawn)
        if shift_handover is not None:
            cfg.shift_handover = bool(shift_handover)
        if strict_plate_filter is not None:
            cfg.strict_plate_filter = bool(strict_plate_filter)
        if max_steps is not None:
            cfg.max_steps = int(max_steps)
        if obs_size is not None:
            cfg.obs_size = int(obs_size)
        if obs_width is not None:
            cfg.obs_width = int(obs_width)
        if obs_height is not None:
            cfg.obs_height = int(obs_height)
        if square_tight_crop is not None:
            cfg.square_tight_crop = bool(square_tight_crop)

        self.config = cfg
        self.render_mode = render_mode
        self.params = JaxSimParams.from_sim_config(cfg)
        self.jax_env = ChefBenchJaxEnv(
            dish_id=cfg.dish_id,
            obs_size=cfg.obs_size,
            obs_width=cfg.obs_width,
            obs_height=cfg.obs_height,
            params=self.params,
            square_tight_crop=cfg.square_tight_crop,
            return_terminal_obs=False,
        )

        self.action_space = spaces.Discrete(self.jax_env.num_actions)
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=self.jax_env.obs_shape,
            dtype=np.uint8,
        )

        self._jax_key = jax.random.PRNGKey(int(cfg.seed))
        self._state: JaxKitchenState | None = None
        self._last_obs: np.ndarray | None = None

        @jax.jit
        def _jit_reset(key: jax.Array, dish_idx: jax.Array, hide_flag: jax.Array) -> tuple[jax.Array, JaxKitchenState]:
            return self.jax_env.reset(key, dish_idx=dish_idx, hide_vessel_contents=hide_flag)

        @jax.jit
        def _jit_step(
            key: jax.Array,
            state: JaxKitchenState,
            action: jax.Array,
        ) -> tuple[jax.Array, JaxKitchenState, jax.Array, jax.Array, jax.Array]:
            obs, next_st, rew, term, trunc, _ = self.jax_env.step(key, state, action, auto_reset=False)
            return obs, next_st, rew, term, trunc

        self._jit_reset = _jit_reset
        self._jit_step = _jit_step

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._jax_key = jax.random.PRNGKey(int(seed))
        self._jax_key, subkey = jax.random.split(self._jax_key)

        opts = options or {}
        d_id = opts.get("dish_id") or self.config.dish_id
        if d_id not in DISH_TO_IDX:
            raise KeyError(f"Unknown dish_id: {d_id}")
        hide_opt = opts.get("hide_vessel_contents")
        hide_flag = self.config.hide_vessel_contents if hide_opt is None else bool(hide_opt)

        obs_jax, state = self._jit_reset(
            subkey,
            jnp.int32(DISH_TO_IDX[d_id]),
            jnp.bool_(hide_flag),
        )
        self._state = state
        obs_np = np.asarray(obs_jax, dtype=np.uint8)
        self._last_obs = obs_np
        return obs_np, _build_info(state)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._state is None:
            raise RuntimeError("Call reset() before step().")
        self._jax_key, subkey = jax.random.split(self._jax_key)
        obs_jax, next_st, rew, term, trunc = self._jit_step(
            subkey,
            self._state,
            jnp.int32(int(action)),
        )
        self._state = next_st
        obs_np = np.asarray(obs_jax, dtype=np.uint8)
        self._last_obs = obs_np
        return obs_np, float(rew), bool(term), bool(trunc), _build_info(next_st)

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        if self._last_obs is None:
            return None
        return self._last_obs.copy()

    def close(self) -> None:
        self._state = None
        self._last_obs = None
        super().close()
