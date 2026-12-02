"""Pure-JAX vectorized visual-based environment wrapper for ChefBench 3D."""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp

from .mesh_atlas import JaxRenderAtlas, get_render_atlas
from .renderer_jax import render_rgb_jax
from .sim_jax import reset_sim, step_sim
from .state import JaxKitchenState, JaxSimParams
from .tokens import DISH_TO_IDX, METRIC_DISHES_SERVED


class ChefBenchJaxEnv:
    """Pure-JAX vectorized visual-based ChefBench-3D environment (`uint8[H, W, 3]`)."""

    num_actions: int = 15

    def __init__(
        self,
        dish_id: str = "beef_wellington",
        obs_size: int | None = 256,
        obs_width: int = 256,
        obs_height: int = 256,
        params: JaxSimParams | None = None,
        square_tight_crop: bool = True,
        return_terminal_obs: bool = False,
    ) -> None:
        if dish_id not in DISH_TO_IDX:
            raise KeyError(f"Unknown dish_id: {dish_id}")

        self.dish_id = dish_id
        self.default_dish_idx = DISH_TO_IDX[dish_id]
        self.params = params or JaxSimParams()
        self.square_tight_crop = bool(square_tight_crop)
        self.return_terminal_obs = bool(return_terminal_obs)

        if obs_size is not None:
            self.obs_width = int(obs_size)
            self.obs_height = int(obs_size)
        else:
            self.obs_width = int(obs_width)
            self.obs_height = int(obs_height)

        self._atlas: JaxRenderAtlas = get_render_atlas(
            width=self.obs_width,
            height=self.obs_height,
            square_tight_crop=self.square_tight_crop,
        )

    @property
    def obs_shape(self) -> tuple[int, int, int]:
        return (self.obs_height, self.obs_width, 3)

    def get_obs(self, state: JaxKitchenState) -> jax.Array:
        return render_rgb_jax(state, self._atlas, burn_grace_sec=self.params.burn_grace_sec)

    def reset(
        self,
        key: jax.Array,
        dish_idx: jax.Array | int | None = None,
        hide_vessel_contents: jax.Array | bool | None = None,
    ) -> tuple[jax.Array, JaxKitchenState]:
        d_idx = self.default_dish_idx if dish_idx is None else dish_idx
        rng_u32 = jax.random.bits(key, dtype=jnp.uint32)
        state = reset_sim(
            d_idx,
            self.params,
            rng_state=rng_u32,
            hide_vessel_contents=hide_vessel_contents,
        )
        return self.get_obs(state), state

    def step(
        self,
        key: jax.Array,
        state: JaxKitchenState,
        action: jax.Array | int,
        auto_reset: bool = True,
    ) -> tuple[jax.Array, JaxKitchenState, jax.Array, jax.Array, jax.Array, dict[str, Any]]:
        next_state, reward, terminated, truncated = step_sim(state, action, self.params)
        done = terminated | truncated

        info: dict[str, Any] = {
            "success": terminated,
            "terminated": terminated,
            "truncated": truncated,
            "done": done,
            "step_count": next_state.step_count,
            "dishes_served": next_state.metrics[METRIC_DISHES_SERVED],
            "metrics": next_state.metrics,
        }

        if auto_reset:
            if self.return_terminal_obs:
                info["terminal_observation"] = self.get_obs(next_state)
            next_rng = jax.random.bits(key, dtype=jnp.uint32)
            fresh_state = reset_sim(
                next_state.dish_idx,
                self.params,
                rng_state=next_rng,
                hide_vessel_contents=next_state.hide_vessel_contents,
            )
            final_state = jax.tree_util.tree_map(
                lambda a, b: jnp.where(done, a, b),
                fresh_state,
                next_state,
            )
        else:
            final_state = next_state

        obs = self.get_obs(final_state)
        return obs, final_state, reward, terminated, truncated, info

    def make_vec_functions(
        self,
        auto_reset: bool = True,
    ) -> tuple[
        Callable[[jax.Array, jax.Array | None], tuple[jax.Array, JaxKitchenState]],
        Callable[[jax.Array, JaxKitchenState, jax.Array], tuple[jax.Array, JaxKitchenState, jax.Array, jax.Array, jax.Array, dict[str, Any]]],
    ]:
        """Return jitted, vmapped (reset_vmap, step_vmap) functions for batched RL rollouts."""

        @jax.jit
        def reset_vmap(keys: jax.Array, dish_idxs: jax.Array | None = None) -> tuple[jax.Array, JaxKitchenState]:
            if dish_idxs is None:
                return jax.vmap(lambda k: self.reset(k, None))(keys)
            return jax.vmap(self.reset)(keys, dish_idxs)

        @jax.jit
        def step_vmap(
            keys: jax.Array,
            states: JaxKitchenState,
            actions: jax.Array,
        ) -> tuple[jax.Array, JaxKitchenState, jax.Array, jax.Array, jax.Array, dict[str, Any]]:
            return jax.vmap(lambda k, s, a: self.step(k, s, a, auto_reset=auto_reset))(keys, states, actions)

        return reset_vmap, step_vmap

    def rollout_scan(
        self,
        key: jax.Array,
        num_envs: int,
        num_steps: int,
        policy_fn: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
    ) -> tuple[JaxKitchenState, dict[str, jax.Array]]:
        """Run a compiled `jax.lax.scan` batched rollout over `num_envs` x `num_steps`."""
        reset_vmap, step_vmap = self.make_vec_functions(auto_reset=True)
        key, reset_key = jax.random.split(key)
        init_obs, init_state = reset_vmap(jax.random.split(reset_key, num_envs))

        if policy_fn is None:
            def policy_fn(k: jax.Array, obs_b: jax.Array) -> jax.Array:
                del obs_b
                return jax.random.randint(k, (num_envs,), 0, self.num_actions, dtype=jnp.int32)

        def scan_step(carry: tuple[jax.Array, jax.Array, JaxKitchenState], _: None) -> tuple:
            rng, obs, st = carry
            rng, act_key, step_key = jax.random.split(rng, 3)
            acts = policy_fn(act_key, obs)
            next_obs, next_st, rew, term, trunc, info = step_vmap(
                jax.random.split(step_key, num_envs),
                st,
                acts,
            )
            return (rng, next_obs, next_st), {
                "reward": rew,
                "terminated": term,
                "truncated": trunc,
                "action": acts,
                "success": info["success"],
            }

        (_, _, final_state), traj = jax.lax.scan(
            scan_step,
            (key, init_obs, init_state),
            None,
            length=int(num_steps),
        )
        return final_state, traj
