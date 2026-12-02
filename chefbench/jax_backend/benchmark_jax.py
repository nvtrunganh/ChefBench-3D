"""Benchmark Pure-JAX visual throughput on GPU/TPU/CPU and verify 4x4 SSAA RGB-D visual fidelity."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from ..config import Action
from ..layout import STATION_BY_ID, approach_point_for_station
from .baker import render_exact_ssaa_reference
from .env_jax import ChefBenchJaxEnv
from .mesh_atlas import get_render_atlas
from .renderer_jax import render_rgb_jax
from .sim_jax import reset_sim, step_sim
from .state import JaxSimParams
from .tokens import DISH_TO_IDX


def bench_visual_throughput(obs_size: int = 256, batch_size: int = 64, steps: int = 100) -> dict[str, float]:
    """Measure XLA compilation time and steady-state `vmap`/`lax.scan` RGB throughput."""
    env = ChefBenchJaxEnv(dish_id="beef_wellington", obs_size=obs_size)
    key = jax.random.PRNGKey(0)

    @jax.jit
    def run_rollout(k: jax.Array) -> jax.Array:
        def obs_consuming_policy(pk: jax.Array, obs_b: jax.Array) -> jax.Array:
            obs_act = jnp.sum(obs_b[:, ::8, ::8, :].astype(jnp.int32), axis=(1, 2, 3)) % env.num_actions
            rnd = jax.random.randint(pk, (batch_size,), 0, env.num_actions, dtype=jnp.int32)
            return (rnd + obs_act) % env.num_actions

        final_st, traj = env.rollout_scan(k, num_envs=batch_size, num_steps=steps, policy_fn=obs_consuming_policy)
        last_obs = jax.vmap(env.get_obs)(final_st)
        return traj["reward"].sum() + jnp.mean(last_obs.astype(jnp.float32))

    t0 = time.perf_counter()
    res = run_rollout(key)
    res.block_until_ready()
    compile_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    res2 = run_rollout(jax.random.PRNGKey(1))
    res2.block_until_ready()
    run_sec = time.perf_counter() - t1

    total_steps = batch_size * steps
    return {
        "compile_sec": compile_sec,
        "run_sec": run_sec,
        "fps": total_steps / max(run_sec, 1e-9),
    }


def _build_showcase_states(obs_size: int = 256) -> list[tuple[str, object]]:
    """Construct 4 representative kitchen states via deterministic simulation steps."""
    import math

    def dir_act(dx: float, dz: float) -> int:
        octant = int(round(math.atan2(dz, dx) / (math.pi / 4.0))) % 8
        return [
            Action.MOVE_E, Action.MOVE_SE, Action.MOVE_S, Action.MOVE_SW,
            Action.MOVE_W, Action.MOVE_NW, Action.MOVE_N, Action.MOVE_NE,
        ][octant]

    def walk_and_act(st, sid: str, action: int, step_fn, repeats: int = 1):
        ax, az, ayaw = approach_point_for_station(STATION_BY_ID[sid])
        for _ in range(40):
            dx, dz = ax - float(st.chef_x), az - float(st.chef_z)
            if math.hypot(dx, dz) <= 0.18:
                break
            st, _, _, _ = step_fn(st, jnp.int32(dir_act(dx, dz)))
        st, _, _, _ = step_fn(st, jnp.int32(dir_act(-math.sin(ayaw), -math.cos(ayaw))))
        for _ in range(repeats):
            st, _, _, _ = step_fn(st, jnp.int32(action))
        return st

    cfg_open = JaxSimParams(randomize_spawn=False, hide_vessel_contents=False)
    cfg_hide = JaxSimParams(randomize_spawn=False, hide_vessel_contents=True)

    step_open = jax.jit(lambda s, a: step_sim(s, a, cfg_open))
    step_hide = jax.jit(lambda s, a: step_sim(s, a, cfg_hide))

    # 1. Holding meat near center
    st1 = reset_sim(DISH_TO_IDX["beef_wellington"], cfg_open)
    st1 = walk_and_act(st1, "fridge_1_0", int(Action.INTERACT_0), step_open)
    for _ in range(4):
        st1, _, _, _ = step_open(st1, jnp.int32(Action.MOVE_SE))

    # 2. Pot cooking open on stove with chopped_tomato + chopped_onion + water (simple_tomato_soup)
    def run_soup_to_cook(step_fn, params):
        s = reset_sim(DISH_TO_IDX["simple_tomato_soup"], params)
        s = walk_and_act(s, "cookware_0_1", int(Action.INTERACT_2), step_fn)
        s = walk_and_act(s, "stove_1_4", int(Action.INTERACT_0), step_fn)
        s = walk_and_act(s, "veggies_2_0", int(Action.INTERACT_0), step_fn)
        s = walk_and_act(s, "chop_0_3", int(Action.INTERACT_0), step_fn)
        s = walk_and_act(s, "chop_0_3", int(Action.WORK), step_fn, repeats=4)
        s = walk_and_act(s, "chop_0_3", int(Action.INTERACT_0), step_fn)
        s = walk_and_act(s, "stove_1_4", int(Action.INTERACT_0), step_fn)
        s = walk_and_act(s, "veggies_2_0", int(Action.INTERACT_1), step_fn)
        s = walk_and_act(s, "chop_0_3", int(Action.INTERACT_0), step_fn)
        s = walk_and_act(s, "chop_0_3", int(Action.WORK), step_fn, repeats=4)
        s = walk_and_act(s, "chop_0_3", int(Action.INTERACT_0), step_fn)
        s = walk_and_act(s, "stove_1_4", int(Action.INTERACT_0), step_fn)
        s = walk_and_act(s, "sink_0_2", int(Action.INTERACT_0), step_fn)
        s = walk_and_act(s, "stove_1_4", int(Action.INTERACT_0), step_fn)
        for _ in range(25):
            s, _, _, _ = step_fn(s, jnp.int32(Action.IDLE))
        return s

    st2 = run_soup_to_cook(step_open, cfg_open)

    # 3. POMDP closed lid cooking
    st3 = run_soup_to_cook(step_hide, cfg_hide)

    # 4. Finished plated dish placed on counter_4_4 + Chef holding burnt_food or washed_fish
    st4 = st2
    for _ in range(50):
        st4, _, _, _ = step_open(st4, jnp.int32(Action.IDLE))
    st4 = walk_and_act(st4, "plates_5_1", int(Action.INTERACT_0), step_open)
    st4 = walk_and_act(st4, "stove_1_4", int(Action.INTERACT_0), step_open)
    st4 = walk_and_act(st4, "counter_4_4", int(Action.INTERACT_0), step_open)
    for _ in range(4):
        st4, _, _, _ = step_open(st4, jnp.int32(Action.MOVE_N))

    del obs_size
    return [
        ("hold_meat", st1),
        ("open_pot_cook", st2),
        ("pomdp_closed_lid", st3),
        ("plated_soup", st4),
    ]


def save_visual_comparison(
    out_path: str | Path,
    obs_size: int = 256,
    scale: int = 2,
) -> tuple[Path, list[tuple[str, float]]]:
    """Render 2x4 side-by-side grid: Exact 4x4 SSAA Reference (top) vs JAX Impostor (bottom)."""
    atlas = get_render_atlas(width=obs_size, height=obs_size)
    j_render = jax.jit(lambda s: render_rgb_jax(s, atlas))

    pairs: list[tuple[str, np.ndarray, np.ndarray, float]] = []
    for label, st in _build_showcase_states(obs_size=obs_size):
        ref_img = render_exact_ssaa_reference(st, width=obs_size, height=obs_size, ssaa=4)
        jax_img = np.asarray(j_render(st))
        mad = float(np.abs(ref_img.astype(np.float32) - jax_img.astype(np.float32)).mean())
        pairs.append((label, ref_img, jax_img, mad))

    tile = obs_size * scale
    gap = 4
    canvas = np.full((tile * 2 + gap, tile * len(pairs) + gap * (len(pairs) - 1), 3), 24, dtype=np.uint8)
    mads: list[tuple[str, float]] = []
    for col, (label, ref_img, jax_img, mad) in enumerate(pairs):
        x0 = col * (tile + gap)
        ref_up = np.repeat(np.repeat(ref_img, scale, axis=0), scale, axis=1)
        jax_up = np.repeat(np.repeat(jax_img, scale, axis=0), scale, axis=1)
        canvas[0:tile, x0 : x0 + tile] = ref_up
        canvas[tile + gap : tile * 2 + gap, x0 : x0 + tile] = jax_up
        mads.append((label, mad))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out)
    return out, mads


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Pure-JAX visual throughput and verify 3D fidelity.")
    parser.add_argument("--obs-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 16, 64])
    parser.add_argument("--verify-visual", default=None, help="Optional path to save Exact vs Impostor comparison PNG.")
    args = parser.parse_args()

    print(f"JAX devices: {jax.devices()}")
    for b in args.batches:
        stats = bench_visual_throughput(obs_size=args.obs_size, batch_size=b, steps=args.steps)
        print(
            f"obs={args.obs_size}x{args.obs_size} | B={b:4d} | compile={stats['compile_sec']:5.2f}s | "
            f"throughput={stats['fps']:10.1f} steps/sec"
        )

    if args.verify_visual:
        out, mads = save_visual_comparison(args.verify_visual, obs_size=args.obs_size)
        for label, mad in mads:
            print(f"Visual parity [{label}]: MAD={mad:.3f} / 255")
        print(f"Saved comparison image to {out}")


if __name__ == "__main__":
    main()
