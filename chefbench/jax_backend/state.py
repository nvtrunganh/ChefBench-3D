"""Immutable PyTree state and static parameters for Pure-JAX ChefBench-3D."""

from __future__ import annotations

from flax import struct
import jax.numpy as jnp

from ..config import SimConfig


@struct.dataclass
class JaxSimParams:
    """Static simulation parameters (compile-time or pytree-static config)."""

    seed: int = 0
    dt: float = 1.0 / 15.0
    max_steps: int = 0  # 0 -> per-recipe recommended_max_steps (5400 for tasting menu)
    hide_vessel_contents: bool = False
    auto_close_lid_on_cook: bool = True
    randomize_spawn: bool = True
    shift_handover: bool = False
    strict_plate_filter: bool = True
    burn_grace_sec: float = 2.8
    move_speed: float = 4.0
    work_step_progress: float = 0.25

    @classmethod
    def from_sim_config(cls, cfg: SimConfig) -> JaxSimParams:
        return cls(
            seed=int(cfg.seed),
            dt=float(cfg.dt),
            max_steps=int(cfg.max_steps) if cfg.max_steps is not None else 0,
            hide_vessel_contents=bool(cfg.hide_vessel_contents),
            auto_close_lid_on_cook=bool(cfg.auto_close_lid_on_cook),
            randomize_spawn=bool(cfg.randomize_spawn),
            shift_handover=bool(cfg.shift_handover),
            strict_plate_filter=bool(cfg.strict_plate_filter),
            burn_grace_sec=float(cfg.burn_grace_sec),
            move_speed=float(cfg.move_speed),
            work_step_progress=float(cfg.work_step_progress),
        )


@struct.dataclass
class JaxKitchenState:
    """Fixed-shape JAX PyTree representing the complete 6x5 kitchen simulation state."""

    rng_state: jnp.ndarray             # uint32 ()
    step_count: jnp.ndarray            # int32 ()
    max_steps: jnp.ndarray             # int32 ()
    dish_idx: jnp.ndarray              # int32 () in [0..13]
    courses: jnp.ndarray               # int32 (3,)
    num_courses: jnp.ndarray           # int32 ()
    course_index: jnp.ndarray          # int32 ()
    hide_vessel_contents: jnp.ndarray  # bool ()

    # Chef pose
    chef_x: jnp.ndarray                # float32 ()
    chef_z: jnp.ndarray                # float32 ()
    chef_yaw: jnp.ndarray              # float32 ()

    # Unified 22 item slots: [0..17]=stations, [18]=held_item, [19..21]=cookware_slots
    slot_type: jnp.ndarray             # int8 (22,)
    food_token: jnp.ndarray            # int32 (22,)
    food_prep: jnp.ndarray             # int8 (22,)
    food_washed: jnp.ndarray           # bool (22,)
    food_work_prog: jnp.ndarray        # float32 (22,)

    vessel_kind: jnp.ndarray           # int8 (22,)
    vessel_contents: jnp.ndarray       # int32 (22, 4)
    vessel_count: jnp.ndarray          # int8 (22,)
    vessel_result: jnp.ndarray         # int32 (22,)
    vessel_cook_time: jnp.ndarray      # float32 (22,)
    vessel_target_time: jnp.ndarray    # float32 (22,)
    vessel_cook_threshold: jnp.ndarray # float32 (22,)
    vessel_overcook: jnp.ndarray       # float32 (22,)
    vessel_state: jnp.ndarray          # int8 (22,)
    vessel_dirty: jnp.ndarray          # bool (22,)
    vessel_wash_prog: jnp.ndarray      # float32 (22,)
    vessel_lid_closed: jnp.ndarray     # bool (22,)

    plate_items: jnp.ndarray           # int32 (22, 8)
    plate_count: jnp.ndarray           # int8 (22,)
    plate_dish_idx: jnp.ndarray        # int32 (22,)

    # Episode tracking
    achieved_milestones: jnp.ndarray   # bool (6,)
    terminated: jnp.ndarray            # bool ()
    truncated: jnp.ndarray             # bool ()
    metrics: jnp.ndarray               # int32 (7,)
