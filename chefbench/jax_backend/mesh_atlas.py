"""Pre-baked 4x4 SSAA RGB-D impostor atlas, static kitchen background, and dish thumbnails."""

from __future__ import annotations

from functools import lru_cache
import math

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np

from ..config import FIXED_CAMERA_EYE, FIXED_CAMERA_TARGET, compute_camera_fov
from ..mesh_library import get_mesh_library, resolve_food_mesh_key
from ..recipes import RECIPES
from .baker import (
    bake_dish_thumbnails_ssaa,
    bake_sprite_rgbd_ssaa,
    bake_static_kitchen_ssaa,
    look_at,
)
from .tokens import (
    DISH_IDS,
    ID_TO_TOKEN,
    NUM_BASE_RECIPES,
    NUM_TOKENS,
    PREP_NAMES,
    VESSEL_NAMES,
)

PROP_Z_BANDS: tuple[float, float, float] = (-2.0, 0.0, 2.0)
CHEF_Z_BANDS: tuple[float, float, float] = (-1.1, 0.0, 1.1)


@struct.dataclass
class JaxRenderAtlas:
    """Pre-baked 4x4 SSAA static scene and perspective-scaled 3D RGB-D impostor sprites."""

    width: int = struct.field(pytree_node=False)
    height: int = struct.field(pytree_node=False)
    prop_sprite_size: int = struct.field(pytree_node=False)
    chef_sprite_size: int = struct.field(pytree_node=False)
    pad_margin: int = struct.field(pytree_node=False)

    view: jnp.ndarray                    # float32 (4, 4)
    fov_deg: float = struct.field(pytree_node=False)
    f_val: float = struct.field(pytree_node=False)
    aspect: float = struct.field(pytree_node=False)

    static_bg_rgb_pad: jnp.ndarray       # float32 (H + 2M, W + 2M, 3)
    static_bg_zbuf_pad: jnp.ndarray      # float32 (H + 2M, W + 2M)
    dish_thumbs: jnp.ndarray             # uint8 (13, TH, TW, 3)

    # 8-yaw x 3-Z-band 4x4 SSAA RGB-D Chef sprites
    chef_rgb: jnp.ndarray                # uint8 (8, 3, S_c, S_c, 3)
    chef_alpha: jnp.ndarray              # float16 (8, 3, S_c, S_c)
    chef_rel_z: jnp.ndarray              # float16 (8, 3, S_c, S_c)
    chef_d_ref: jnp.ndarray              # float32 (3,)

    # Unified 3-Z-band 4x4 SSAA RGB-D Prop / Food / Cookware / Plate / Dish sprites
    prop_rgb: jnp.ndarray                # uint8 (N_PROPS, 3, S_p, S_p, 3)
    prop_alpha: jnp.ndarray              # float16 (N_PROPS, 3, S_p, S_p)
    prop_rel_z: jnp.ndarray              # float16 (N_PROPS, 3, S_p, S_p)
    prop_d_ref: jnp.ndarray              # float32 (3,)

    plate_empty_mesh_id: int = struct.field(pytree_node=False)
    dish_mesh_ids: jnp.ndarray           # int32 (13,)
    vessel_mesh_ids: jnp.ndarray         # int32 (4,)
    vessel_dirty_mesh_ids: jnp.ndarray   # int32 (4,)
    lid_mesh_ids: jnp.ndarray            # int32 (4,)
    food_mesh_lut: jnp.ndarray           # int32 (NUM_TOKENS, 5, 2)
    vessel_content_mesh_lut: jnp.ndarray # int32 (NUM_TOKENS,)


@lru_cache(maxsize=8)
def get_render_atlas(
    width: int = 256,
    height: int = 256,
    square_tight_crop: bool = True,
) -> JaxRenderAtlas:
    """Build and cache 4x4 SSAA static background, thumbnails, and 3D RGB-D impostor sprites."""
    w, h = int(width), int(height)
    view_np = look_at(
        np.array(FIXED_CAMERA_EYE, dtype=np.float32),
        np.array(FIXED_CAMERA_TARGET, dtype=np.float32),
    )
    aspect = float(w) / max(float(h), 1.0)
    fov_deg = compute_camera_fov(w, h, square_tight_crop=square_tight_crop)
    f_val = float(1.0 / np.tan(np.deg2rad(fov_deg) * 0.5))

    prop_sprite_size = max(24, int(math.ceil(0.24 * h)))
    if prop_sprite_size % 2 != 0:
        prop_sprite_size += 1
    chef_sprite_size = max(36, int(math.ceil(0.32 * h)))
    if chef_sprite_size % 2 != 0:
        chef_sprite_size += 1
    pad_margin = max(prop_sprite_size, chef_sprite_size) // 2 + 2

    mesh_lib = get_mesh_library()

    # 1. Pre-bake padded static kitchen background (4x4 SSAA up to 256px, 2x2 SSAA above)
    bg_ssaa = 4 if max(w, h) <= 256 else 2
    st_tris, st_cols = mesh_lib["static_kitchen"]
    bg_rgb_pad, bg_zbuf_pad = bake_static_kitchen_ssaa(
        st_tris,
        st_cols,
        view_np,
        fov_deg,
        w,
        h,
        pad_margin,
        ssaa=bg_ssaa,
    )

    # 2. Pre-bake 4x4 SSAA dish thumbnails for Order Card
    card_size = max(20, int(round(min(w, h) * 0.20)))
    thumbs = bake_dish_thumbnails_ssaa(mesh_lib, card_size, ssaa=4)

    # 3. Pre-bake 4x4 SSAA 8-yaw x 3-Z-band Chef RGB-D impostor sprites
    chef_raw_t, chef_raw_c = mesh_lib["chef"]
    chef_rgb = np.zeros((8, 3, chef_sprite_size, chef_sprite_size, 3), dtype=np.uint8)
    chef_alpha = np.zeros((8, 3, chef_sprite_size, chef_sprite_size), dtype=np.float16)
    chef_rel_z = np.full((8, 3, chef_sprite_size, chef_sprite_size), 100.0, dtype=np.float16)
    chef_d_ref = np.zeros((3,), dtype=np.float32)

    for z_idx, z_val in enumerate(CHEF_Z_BANDS):
        for yaw_idx in range(8):
            yaw = float(yaw_idx) * (math.pi / 4.0)
            rgb, alpha, rz, d_ref = bake_sprite_rgbd_ssaa(
                chef_raw_t,
                chef_raw_c,
                ref_pos=(0.0, 0.0, z_val),
                proj_dy=0.65,
                yaw=yaw,
                view=view_np,
                fov_deg=fov_deg,
                width=w,
                height=h,
                sprite_size=chef_sprite_size,
                ssaa=4,
            )
            chef_rgb[yaw_idx, z_idx] = rgb
            chef_alpha[yaw_idx, z_idx] = alpha
            chef_rel_z[yaw_idx, z_idx] = rz
            chef_d_ref[z_idx] = d_ref

    # 4. Register every dynamic prop/food/cookware/lid/plate/dish mesh & bake 4x4 SSAA RGB-D sprites
    key_to_id: dict[str, int] = {"": 0}
    ordered_keys: list[str] = [""]

    def register_key(k: str) -> int:
        if k not in key_to_id:
            key_to_id[k] = len(ordered_keys)
            ordered_keys.append(k)
        return key_to_id[k]

    plate_empty_id = register_key("plate_empty")

    dish_ids_arr = np.zeros((NUM_BASE_RECIPES,), dtype=np.int32)
    for i, did in enumerate(DISH_IDS):
        dish_ids_arr[i] = register_key(RECIPES[did].visual_model)

    vessel_ids = np.zeros((4,), dtype=np.int32)
    dirty_ids = np.zeros((4,), dtype=np.int32)
    lid_ids = np.zeros((4,), dtype=np.int32)
    for i, vn in enumerate(VESSEL_NAMES):
        if vn in ("pan", "saucepan", "pot"):
            vessel_ids[i] = register_key(f"vessel_{vn}")
            dirty_ids[i] = register_key(f"vessel_dirty_ring_{vn}")
        if vn in ("pot", "saucepan"):
            lid_ids[i] = register_key(f"lid_{vn}")
        elif vn == "oven_tray":
            lid_ids[i] = register_key("oven_shutter")

    food_mesh_lut = np.zeros((NUM_TOKENS, len(PREP_NAMES), 2), dtype=np.int32)
    vessel_content_lut = np.zeros((NUM_TOKENS,), dtype=np.int32)
    for tid in range(1, NUM_TOKENS):
        tok = ID_TO_TOKEN[tid]
        vessel_content_lut[tid] = register_key(resolve_food_mesh_key(tok))
        for pid, pname in enumerate(PREP_NAMES):
            for wid in (0, 1):
                mkey = resolve_food_mesh_key(tok, prep=pname, washed=bool(wid))
                food_mesh_lut[tid, pid, wid] = register_key(mkey)

    n_props = len(ordered_keys)
    prop_rgb = np.zeros((n_props, 3, prop_sprite_size, prop_sprite_size, 3), dtype=np.uint8)
    prop_alpha = np.zeros((n_props, 3, prop_sprite_size, prop_sprite_size), dtype=np.float16)
    prop_rel_z = np.full((n_props, 3, prop_sprite_size, prop_sprite_size), 100.0, dtype=np.float16)
    prop_d_ref = np.zeros((3,), dtype=np.float32)

    for z_idx, z_val in enumerate(PROP_Z_BANDS):
        for mid in range(1, n_props):
            raw_t, raw_c = mesh_lib[ordered_keys[mid]]
            rgb, alpha, rz, d_ref = bake_sprite_rgbd_ssaa(
                raw_t,
                raw_c,
                ref_pos=(0.0, 0.90, z_val),
                proj_dy=0.14,
                yaw=0.0,
                view=view_np,
                fov_deg=fov_deg,
                width=w,
                height=h,
                sprite_size=prop_sprite_size,
                ssaa=4,
            )
            prop_rgb[mid, z_idx] = rgb
            prop_alpha[mid, z_idx] = alpha
            prop_rel_z[mid, z_idx] = rz
            prop_d_ref[z_idx] = d_ref

    with jax.ensure_compile_time_eval():
        return JaxRenderAtlas(
            width=w,
            height=h,
            prop_sprite_size=prop_sprite_size,
            chef_sprite_size=chef_sprite_size,
            pad_margin=pad_margin,
            view=jnp.asarray(view_np),
            fov_deg=fov_deg,
            f_val=f_val,
            aspect=aspect,
            static_bg_rgb_pad=jnp.asarray(bg_rgb_pad),
            static_bg_zbuf_pad=jnp.asarray(bg_zbuf_pad),
            dish_thumbs=jnp.asarray(thumbs),
            chef_rgb=jnp.asarray(chef_rgb),
            chef_alpha=jnp.asarray(chef_alpha),
            chef_rel_z=jnp.asarray(chef_rel_z),
            chef_d_ref=jnp.asarray(chef_d_ref),
            prop_rgb=jnp.asarray(prop_rgb),
            prop_alpha=jnp.asarray(prop_alpha),
            prop_rel_z=jnp.asarray(prop_rel_z),
            prop_d_ref=jnp.asarray(prop_d_ref),
            plate_empty_mesh_id=plate_empty_id,
            dish_mesh_ids=jnp.asarray(dish_ids_arr),
            vessel_mesh_ids=jnp.asarray(vessel_ids),
            vessel_dirty_mesh_ids=jnp.asarray(dirty_ids),
            lid_mesh_ids=jnp.asarray(lid_ids),
            food_mesh_lut=jnp.asarray(food_mesh_lut),
            vessel_content_mesh_lut=jnp.asarray(vessel_content_lut),
        )
