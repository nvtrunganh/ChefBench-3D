# ChefBench 3D

A Pure-JAX, fixed-camera, visual-based long-horizon 3D culinary RL benchmark engineered for maximum throughput on GPU/TPU.

## Core Design
- **Visual-Only End-to-End RL (`uint8[H, W, 3]`)**: Agents observe the fixed top-down 3D kitchen camera frame (including the top-left visual Order Card and station progress bars) with no privileged vector shortcuts.
- **Pure-JAX Single Source of Truth**: Both the 15 Hz kitchen simulation (`jax_backend/sim_jax.py`) and the 4×4 SSAA perspective-scaled 3D RGB-D impostor renderer (`jax_backend/renderer_jax.py`) compile into XLA via `jax.vmap` and `jax.lax.scan`, eliminating CPU↔GPU roundtrips and OpenGL/GLFW dependencies on headless GPU/TPU clusters.
- **13 Compositional Recipes + 3-Course Menu**: Tier 0 (`simple_tomato_soup`, 5 steps) through Tier 3 multi-branch recipes (`royal_mille_feuille`, `lasagna_bolognese`, `beef_wellington`, `imperial_surf_turf_pie`, 14–17 steps) and `chefs_tasting_menu` (35+ steps). See [docs/RECIPES.md](docs/RECIPES.md).
- **Anti-Memorization Reset Randomization**: Deterministic SplitMix32 (`uint32`) randomizes initial chef spawn (`randomize_spawn=True`) and optional shift handover (`shift_handover=True`) on `reset()`, defeating open-loop trajectory memorization while keeping cooking physics exact.
- **Optional POMDP Track**: Set `hide_vessel_contents=True` to conceal cooking progress and ingredients inside closed pots, saucepans, and the oven (`Action.TOGGLE_LID` opens/closes lids).

## Installation
```bash
pip install -e .

# Optional: video export helper (chefbench.video.save_mp4) and tests
pip install -e ".[video,dev]"
```

## Quickstart (Pure-JAX Vectorized RL on GPU/TPU)
```python
import jax
import jax.numpy as jnp
from chefbench import ChefBenchJaxEnv, JaxSimParams

params = JaxSimParams(randomize_spawn=True, hide_vessel_contents=False)
env = ChefBenchJaxEnv(dish_id="beef_wellington", obs_size=256, params=params)

reset_vmap, step_vmap = env.make_vec_functions(auto_reset=True)
obs, state = reset_vmap(jax.random.split(jax.random.PRNGKey(0), 256))  # uint8[256, 256, 256, 3]

actions = jnp.zeros((256,), dtype=jnp.int32)
next_obs, next_state, reward, terminated, truncated, info = step_vmap(
    jax.random.split(jax.random.PRNGKey(1), 256), state, actions
)

# Compiled jax.lax.scan rollout
final_state, traj = env.rollout_scan(jax.random.PRNGKey(2), num_envs=256, num_steps=200)
```

## Quickstart (Gymnasium API)
```python
import gymnasium as gym
import chefbench  # registers ChefBench3D-v0

env = gym.make("ChefBench3D-v0", dish_id="beef_wellington", obs_size=256)
obs, info = env.reset(seed=0)  # uint8[256, 256, 3]
obs, reward, terminated, truncated, info = env.step(int(chefbench.Action.MOVE_N))
env.close()
```

### Action Space (`Discrete(15)`)
- `0`: `IDLE`
- `1..8`: 8-directional movement (`MOVE_N` .. `MOVE_NW`)
- `9..12`: `INTERACT_0..3` (direct-pick storage/cookware slot, place, combine, plate, serve)
- `13`: `WORK` (chop, wash, knead pasta, decant cooked vessel)
- `14`: `TOGGLE_LID` (open/close opaque cookware/oven lids in POMDP mode)

## External Video Recording
```python
from chefbench.video import save_mp4

save_mp4("rollout.mp4", frames, fps=15)  # requires chefbench3d[video]
```

## Benchmarks & Tests
```bash
python tools/verify_and_preview.py              # Validate all 28 .glb bounds/materials
python -m chefbench.jax_backend.benchmark_jax   # Measure Pure-JAX RGB throughput
python -m pytest -v tests/                      # Run test suite
```
