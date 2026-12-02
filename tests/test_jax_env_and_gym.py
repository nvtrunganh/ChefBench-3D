"""Tests for Pure-JAX ChefBenchJaxEnv (vmap/scan/auto_reset), Gymnasium API, and video export."""

from __future__ import annotations

from pathlib import Path
import tempfile

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import chefbench
from chefbench import Action, ChefBenchJaxEnv, JaxSimParams
from chefbench.video import save_mp4


def test_jax_vec_env_vmap_scan_and_auto_reset_terminal_obs() -> None:
    params = JaxSimParams(max_steps=6, randomize_spawn=True)
    env = ChefBenchJaxEnv(
        dish_id="simple_tomato_soup",
        obs_size=64,
        params=params,
        return_terminal_obs=True,
    )
    assert env.num_actions == 15
    assert env.obs_shape == (64, 64, 3)

    reset_v, step_v = env.make_vec_functions(auto_reset=True)
    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    obs0, st0 = reset_v(keys)
    assert obs0.shape == (4, 64, 64, 3)
    assert obs0.dtype == jnp.uint8

    # Step 6 times to trigger truncation + auto_reset + terminal_observation
    st = st0
    last_info = {}
    for step_idx in range(6):
        acts = jnp.full((4,), Action.MOVE_S, dtype=jnp.int32)
        obs, st, rew, term, trunc, last_info = step_v(jax.random.split(jax.random.PRNGKey(step_idx + 1), 4), st, acts)

    assert bool(jnp.all(last_info["truncated"])) is True
    assert bool(jnp.all(st.step_count == 0)) is True
    assert "terminal_observation" in last_info
    term_obs = last_info["terminal_observation"]
    assert term_obs.shape == (4, 64, 64, 3)
    assert term_obs.dtype == jnp.uint8
    assert not np.array_equal(np.asarray(obs[0]), np.asarray(term_obs[0]))

    # Scan rollout
    _, traj = env.rollout_scan(jax.random.PRNGKey(42), num_envs=4, num_steps=10)
    assert traj["reward"].shape == (10, 4)
    assert bool(jnp.any(traj["truncated"])) is True


def test_gymnasium_api_wrapper_visual_only() -> None:
    # Default observation resolution must be 256x256
    env = gym.make("ChefBench3D-v0", dish_id="beef_wellington")
    assert isinstance(env.action_space, gym.spaces.Discrete)
    assert env.action_space.n == 15
    assert env.observation_space.shape == (256, 256, 3)
    assert env.observation_space.dtype == np.uint8

    obs0, info0 = env.reset(seed=0)
    assert obs0.shape == (256, 256, 3)
    assert obs0.dtype == np.uint8
    assert info0["dish_id"] == "beef_wellington"
    assert info0["hide_vessel_contents"] is False

    # Reset with options does not mutate base config
    obs1, info1 = env.reset(options={"dish_id": "tarte_tatin", "hide_vessel_contents": True})
    assert info1["dish_id"] == "tarte_tatin"
    assert info1["hide_vessel_contents"] is True
    assert not np.array_equal(obs0, obs1)

    obs2, info2 = env.reset()
    assert info2["dish_id"] == "beef_wellington"
    assert info2["hide_vessel_contents"] is False
    assert not np.array_equal(obs0, obs2)

    obs3, rew, term, trunc, info3 = env.step(int(Action.MOVE_N))
    assert obs3.shape == (256, 256, 3)
    assert obs3.dtype == np.uint8
    assert isinstance(rew, float)
    assert term is False and trunc is False
    assert info3["step_count"] == 1
    assert not np.array_equal(obs2, obs3)

    ren = env.render()
    assert isinstance(ren, np.ndarray)
    assert np.array_equal(ren, obs3)
    env.close()


def test_standalone_video_helper() -> None:
    pytest.importorskip("imageio")
    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(4)]
    with tempfile.TemporaryDirectory() as td:
        out = save_mp4(Path(td) / "clip.mp4", frames, fps=15)
        assert out.exists() and out.stat().st_size > 0
