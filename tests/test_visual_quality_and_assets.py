"""Visual fidelity gates (4x4 SSAA Impostor vs Exact 3D Reference), asset bounds, and repo hygiene."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import trimesh

from chefbench.config import Action
from chefbench.jax_backend import JaxSimParams, get_render_atlas, render_rgb_jax, reset_sim, step_sim
from chefbench.jax_backend.baker import render_exact_ssaa_reference
from chefbench.jax_backend.tokens import DISH_TO_IDX, SLOT_FOOD, SLOT_PLATE, SLOT_VESSEL, STATION_ID_TO_IDX, TOKEN_TO_ID

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "chefbench" / "assets" / "models"


def test_all_28_glb_assets_valid() -> None:
    glb_files = sorted(MODELS_DIR.rglob("*.glb"))
    assert len(glb_files) == 28, f"Expected 28 .glb files, found {len(glb_files)}"

    for glb in glb_files:
        scene = trimesh.load(glb, force="scene")
        assert isinstance(scene, trimesh.Scene)
        assert len(scene.geometry) > 0
        for geom in scene.geometry.values():
            assert isinstance(geom, trimesh.Trimesh)
            assert len(geom.vertices) > 0 and len(geom.faces) > 0
            assert np.all(np.isfinite(geom.vertices))
            mat = getattr(geom.visual, "material", None)
            assert mat is not None and getattr(mat, "baseColorFactor", None) is not None


def test_4x4_ssaa_impostor_matches_exact_3d_reference() -> None:
    obs_size = 256
    atlas = get_render_atlas(width=obs_size, height=obs_size)
    j_render = jax.jit(lambda s: render_rgb_jax(s, atlas))

    params = JaxSimParams(randomize_spawn=False, hide_vessel_contents=False)
    step_fn = jax.jit(lambda s, a: step_sim(s, a, params))

    # 1. Start + walk to front stove (tests front-counter leg occlusion + back/front Chef Z-bands)
    st_back = reset_sim(DISH_TO_IDX["beef_wellington"], params).replace(
        chef_x=jnp.float32(-1.1),
        chef_z=jnp.float32(-0.8),
        chef_yaw=jnp.float32(0.0),
    )
    st_front = st_back.replace(
        chef_x=jnp.float32(0.5),
        chef_z=jnp.float32(1.15),
        chef_yaw=jnp.float32(np.pi),
    )

    # 2. Complex kitchen scene: food on counter, pot with 4 ingredients, dirty pan, plated finished dish
    st_rich = reset_sim(DISH_TO_IDX["royal_mille_feuille"], params)
    s_c0 = STATION_ID_TO_IDX["counter_0_0"]
    s_c5 = STATION_ID_TO_IDX["counter_5_0"]
    s_chop = STATION_ID_TO_IDX["chop_0_3"]
    s_st1 = STATION_ID_TO_IDX["stove_1_4"]
    s_st2 = STATION_ID_TO_IDX["stove_2_4"]
    s_c44 = STATION_ID_TO_IDX["counter_4_4"]

    st_rich = st_rich.replace(
        slot_type=st_rich.slot_type
        .at[s_c0].set(jnp.int8(SLOT_FOOD))
        .at[s_c5].set(jnp.int8(SLOT_FOOD))
        .at[s_chop].set(jnp.int8(SLOT_FOOD))
        .at[s_st1].set(jnp.int8(SLOT_VESSEL))
        .at[s_st2].set(jnp.int8(SLOT_VESSEL))
        .at[s_c44].set(jnp.int8(SLOT_PLATE)),
        food_token=st_rich.food_token
        .at[s_c0].set(jnp.int32(TOKEN_TO_ID["meat"]))
        .at[s_c5].set(jnp.int32(TOKEN_TO_ID["washed_fish"]))
        .at[s_chop].set(jnp.int32(TOKEN_TO_ID["chopped_carrot"])),
        food_prep=st_rich.food_prep
        .at[s_c0].set(jnp.int8(0))
        .at[s_c5].set(jnp.int8(0))
        .at[s_chop].set(jnp.int8(1)),
        food_washed=st_rich.food_washed.at[s_c5].set(True),
        vessel_kind=st_rich.vessel_kind.at[s_st1].set(jnp.int8(2)).at[s_st2].set(jnp.int8(0)),
        vessel_contents=st_rich.vessel_contents.at[s_st1].set(
            jnp.array(
                [
                    TOKEN_TO_ID["meat"],
                    TOKEN_TO_ID["chopped_onion"],
                    TOKEN_TO_ID["chopped_carrot"],
                    TOKEN_TO_ID["water"],
                ],
                dtype=jnp.int32,
            )
        ),
        vessel_count=st_rich.vessel_count.at[s_st1].set(jnp.int8(4)),
        vessel_state=st_rich.vessel_state.at[s_st1].set(jnp.int8(1)),
        vessel_cook_time=st_rich.vessel_cook_time.at[s_st1].set(jnp.float32(3.0)),
        vessel_target_time=st_rich.vessel_target_time.at[s_st1].set(jnp.float32(7.0)),
        vessel_dirty=st_rich.vessel_dirty.at[s_st2].set(True),
        vessel_wash_prog=st_rich.vessel_wash_prog.at[s_st2].set(jnp.float32(0.5)),
        plate_dish_idx=st_rich.plate_dish_idx.at[s_c44].set(jnp.int32(DISH_TO_IDX["beef_wellington"])),
    )

    # 3. POMDP closed lid vs open lid on oven & pot
    st_pomdp_open = st_rich.replace(hide_vessel_contents=jnp.bool_(False))
    st_pomdp_closed = st_rich.replace(
        hide_vessel_contents=jnp.bool_(True),
        vessel_lid_closed=st_rich.vessel_lid_closed
        .at[s_st1].set(True)
        .at[STATION_ID_TO_IDX["oven_3_4"]].set(True),
    )

    for label, st in [
        ("chef_back", st_back),
        ("chef_front_occluded", st_front),
        ("rich_kitchen", st_rich),
        ("pomdp_closed", st_pomdp_closed),
    ]:
        ref = render_exact_ssaa_reference(st, width=obs_size, height=obs_size, ssaa=4)
        imp = np.asarray(j_render(st))
        assert imp.shape == (obs_size, obs_size, 3) and imp.dtype == np.uint8
        mad = float(np.abs(ref.astype(np.float32) - imp.astype(np.float32)).mean())
        assert mad < 6.0, f"{label}: MAD={mad:.2f} exceeded 6.0"

    # POMDP closed lid must produce strong visual difference in rendered RGB
    img_open = np.asarray(j_render(st_pomdp_open))
    img_closed = np.asarray(j_render(st_pomdp_closed))
    assert int(np.abs(img_open.astype(np.int32) - img_closed.astype(np.int32)).sum()) > 1000

    # Moving must update rendered frame
    st_moved, _, _, _ = step_fn(st_back, jnp.int32(Action.MOVE_SE))
    assert not np.array_equal(np.asarray(j_render(st_back)), np.asarray(j_render(st_moved)))


def test_zero_dreamer_or_godot_references() -> None:
    scan_dirs = [ROOT_DIR / "chefbench", ROOT_DIR / "docs", ROOT_DIR / "tools", ROOT_DIR / "tests"]
    scan_files = [ROOT_DIR / "README.md", ROOT_DIR / "pyproject.toml"]
    for d in scan_dirs:
        scan_files.extend(d.rglob("*.py"))
        scan_files.extend(d.rglob("*.md"))

    hits: list[str] = []
    for p in scan_files:
        if p.resolve() == Path(__file__).resolve():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore").lower()
        for kw in ("dreamer", "godot"):
            if kw in text:
                hits.append(f"{p.relative_to(ROOT_DIR)}:{kw}")
    assert not hits, f"Found forbidden references: {hits}"
