"""One-time 4x4 SSAA 3D asset baker and exact 3D reference renderer for ChefBench-3D."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..config import FIXED_CAMERA_EYE, FIXED_CAMERA_TARGET, compute_camera_fov
from ..layout import KITCHEN_STATIONS
from ..mesh_library import get_mesh_library, resolve_food_mesh_key, transform_tris_yaw
from .tokens import (
    ACTIVE_STATION_INDICES,
    DISH_IDS,
    HELD_SLOT,
    ID_TO_TOKEN,
    MAX_PLATE_ITEMS,
    MAX_VESSEL_CONTENTS,
    NUM_BASE_RECIPES,
    PREP_NAMES,
    SINK_IDX,
    SLOT_FOOD,
    SLOT_PLATE,
    SLOT_VESSEL,
    TOKEN_NONE,
    VESSEL_OVEN_TRAY,
    VESSEL_PAN,
    VESSEL_POT,
    VESSEL_SAUCEPAN,
    VSTATE_BURNT,
    VSTATE_COOKED,
    VSTATE_COOKING,
)
from ..recipes import RECIPES

_LIGHT_DIR = np.array([-0.35, 0.82, 0.45], dtype=np.float32)
_LIGHT_DIR /= np.linalg.norm(_LIGHT_DIR)

_QUADRANT_OFFSETS: tuple[tuple[float, float], ...] = (
    (-1.0, -1.0),
    (1.0, -1.0),
    (-1.0, 1.0),
    (1.0, 1.0),
)


def look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Build 4x4 float32 right-handed view matrix."""
    fwd = target - eye
    fwd = fwd / np.linalg.norm(fwd)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, up)
    right = right / np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    view = np.eye(4, dtype=np.float32)
    view[0, :3] = right
    view[1, :3] = cam_up
    view[2, :3] = -fwd
    view[:3, 3] = -view[:3, :3] @ eye
    return view


def project_point_np(
    x: float,
    y: float,
    z: float,
    view: np.ndarray,
    fov_deg: float,
    width: int,
    height: int,
) -> tuple[float, float, float]:
    """Project 3D point to sub-pixel (sx, sy, depth) in full-resolution screen coordinates."""
    p = np.array([x, y, z, 1.0], dtype=np.float32)
    cam = view @ p
    depth = max(float(-cam[2]), 1e-4)
    aspect = float(width) / max(float(height), 1.0)
    f_val = 1.0 / float(np.tan(np.deg2rad(fov_deg) * 0.5))
    x_ndc = (float(cam[0]) * (f_val / aspect)) / depth
    y_ndc = (float(cam[1]) * f_val) / depth
    sx = (x_ndc + 1.0) * 0.5 * float(width)
    sy = (1.0 - y_ndc) * 0.5 * float(height)
    return sx, sy, depth


def rasterize_triangles_onto(
    img: np.ndarray,
    zbuf: np.ndarray,
    tris_list: list[np.ndarray],
    cols_list: list[np.ndarray],
    view: np.ndarray,
    fov_deg: float,
    *,
    full_width: int | None = None,
    full_height: int | None = None,
    x_offset: float = 0.0,
    y_offset: float = 0.0,
    scale_res: float = 1.0,
) -> None:
    """Software Z-buffer triangle rasterizer supporting full-frame or cropped SSAA windows."""
    if not tris_list:
        return
    win_h, win_w = img.shape[:2]
    fw = int(full_width) if full_width is not None else int(round(win_w / scale_res))
    fh = int(full_height) if full_height is not None else int(round(win_h / scale_res))

    tris = np.concatenate(tris_list, axis=0)
    cols = np.concatenate(cols_list, axis=0)

    e1 = tris[:, 1, :] - tris[:, 0, :]
    e2 = tris[:, 2, :] - tris[:, 0, :]
    normals = np.cross(e1, e2)
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)

    ndotl = np.clip(np.sum(normals * _LIGHT_DIR[None, :], axis=1), 0.0, 1.0)
    hemi = 0.5 + 0.5 * normals[:, 1]
    shade = 0.44 + 0.24 * hemi + 0.54 * ndotl
    lit_cols = np.clip(cols * shade[:, None], 0.0, 1.0)

    verts = tris.reshape(-1, 3)
    vh = np.hstack([verts, np.ones((len(verts), 1), dtype=np.float32)])
    cam = (view @ vh.T).T[:, :3].reshape(-1, 3, 3)

    in_front = np.all(cam[:, :, 2] < -0.15, axis=1)
    if not np.any(in_front):
        return
    cam = cam[in_front]
    lit_cols = lit_cols[in_front]

    aspect = float(fw) / max(float(fh), 1.0)
    f_val = 1.0 / np.tan(np.deg2rad(fov_deg) * 0.5)
    depth = -cam[:, :, 2]
    x_ndc = (cam[:, :, 0] * (f_val / aspect)) / depth
    y_ndc = (cam[:, :, 1] * f_val) / depth

    sx = ((x_ndc + 1.0) * 0.5 * float(fw) - float(x_offset)) * float(scale_res)
    sy = ((1.0 - y_ndc) * 0.5 * float(fh) - float(y_offset)) * float(scale_res)

    area2 = (sx[:, 1] - sx[:, 0]) * (sy[:, 2] - sy[:, 0]) - (sy[:, 1] - sy[:, 0]) * (sx[:, 2] - sx[:, 0])
    keep = area2 < -1e-4
    if not np.any(keep):
        return
    sx, sy, depth, lit_cols, area2 = sx[keep], sy[keep], depth[keep], lit_cols[keep], area2[keep]

    min_x = np.clip(np.floor(sx.min(axis=1)).astype(np.int32), 0, win_w - 1)
    max_x = np.clip(np.ceil(sx.max(axis=1)).astype(np.int32), 0, win_w - 1)
    min_y = np.clip(np.floor(sy.min(axis=1)).astype(np.int32), 0, win_h - 1)
    max_y = np.clip(np.ceil(sy.max(axis=1)).astype(np.int32), 0, win_h - 1)

    valid = (max_x >= min_x) & (max_y >= min_y)
    inv_depth = 1.0 / depth
    lit_u8 = np.clip(lit_cols * 255.0, 0.0, 255.0).astype(np.uint8)

    for i in np.nonzero(valid)[0]:
        x0, x1 = int(min_x[i]), int(max_x[i])
        y0, y1 = int(min_y[i]), int(max_y[i])
        ax, ay = sx[i, 0], sy[i, 0]
        bx, by = sx[i, 1], sy[i, 1]
        cx, cy = sx[i, 2], sy[i, 2]
        inv_a = 1.0 / area2[i]

        gx = (np.arange(x0, x1 + 1, dtype=np.float32) + 0.5)[None, :]
        gy = (np.arange(y0, y1 + 1, dtype=np.float32) + 0.5)[:, None]

        w0 = ((bx - gx) * (cy - gy) - (by - gy) * (cx - gx)) * inv_a
        w1 = ((cx - gx) * (ay - gy) - (cy - gy) * (ax - gx)) * inv_a
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        inv_z = w0 * inv_depth[i, 0] + w1 * inv_depth[i, 1] + w2 * inv_depth[i, 2]
        pix_z = 1.0 / np.maximum(inv_z, 1e-6)

        sub_z = zbuf[y0 : y1 + 1, x0 : x1 + 1]
        mask = inside & (pix_z < sub_z)
        if not np.any(mask):
            continue

        sub_z[mask] = pix_z[mask]
        img[y0 : y1 + 1, x0 : x1 + 1][mask] = lit_u8[i]


def downsample_ssaa(img_hi: np.ndarray, ssaa: int) -> np.ndarray:
    """Box-downsample an `(H*ssaa, W*ssaa, 3)` uint8 image to `(H, W, 3)` uint8."""
    if ssaa == 1:
        return img_hi
    h = img_hi.shape[0] // ssaa
    w = img_hi.shape[1] // ssaa
    return (
        img_hi.reshape(h, ssaa, w, ssaa, 3)
        .mean(axis=(1, 3))
        .round()
        .clip(0, 255)
        .astype(np.uint8)
    )


def bake_static_kitchen_ssaa(
    tris: np.ndarray,
    cols: np.ndarray,
    view: np.ndarray,
    fov_deg: float,
    width: int,
    height: int,
    pad_margin: int,
    ssaa: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Bake pre-padded SSAA static kitchen RGB and 1x Z-buffer."""
    bg_hi = np.empty((height * ssaa, width * ssaa, 3), dtype=np.uint8)
    bg_hi[:, :] = (210, 224, 238)
    z_hi = np.full((height * ssaa, width * ssaa), np.inf, dtype=np.float32)
    rasterize_triangles_onto(
        bg_hi,
        z_hi,
        [tris],
        [cols],
        view,
        fov_deg,
        full_width=width,
        full_height=height,
        scale_res=float(ssaa),
    )
    bg_rgb = downsample_ssaa(bg_hi, ssaa)

    bg_dummy = np.empty((height, width, 3), dtype=np.uint8)
    bg_zbuf = np.full((height, width), np.inf, dtype=np.float32)
    rasterize_triangles_onto(
        bg_dummy,
        bg_zbuf,
        [tris],
        [cols],
        view,
        fov_deg,
        full_width=width,
        full_height=height,
        scale_res=1.0,
    )

    m = int(pad_margin)
    bg_rgb_pad = np.pad(bg_rgb, ((m, m), (m, m), (0, 0)), mode="constant", constant_values=0)
    bg_zbuf_pad = np.pad(bg_zbuf, ((m, m), (m, m)), mode="constant", constant_values=np.float32(np.inf))
    return bg_rgb_pad.astype(np.float32), bg_zbuf_pad.astype(np.float32)


def bake_dish_thumbnails_ssaa(
    mesh_lib: dict[str, tuple[np.ndarray, np.ndarray]],
    card_size: int,
    ssaa: int = 4,
) -> np.ndarray:
    """Pre-bake 4x4 SSAA dish thumbnails for the top-left Order Card."""
    thumb_view = look_at(
        np.array([0.0, 0.62, 0.72], dtype=np.float32),
        np.array([0.0, 0.10, 0.0], dtype=np.float32),
    )
    thumbs = np.empty((NUM_BASE_RECIPES, card_size, card_size, 3), dtype=np.uint8)
    hi = card_size * ssaa
    for i, did in enumerate(DISH_IDS):
        vmodel = RECIPES[did].visual_model
        t, c = mesh_lib[vmodel]
        t_img = np.empty((hi, hi, 3), dtype=np.uint8)
        t_img[:, :] = (30, 41, 59)
        t_z = np.full((hi, hi), np.inf, dtype=np.float32)
        rasterize_triangles_onto(
            t_img,
            t_z,
            [t],
            [c],
            thumb_view,
            34.0,
            full_width=card_size,
            full_height=card_size,
            scale_res=float(ssaa),
        )
        thumbs[i] = downsample_ssaa(t_img, ssaa)
    return thumbs


def bake_sprite_rgbd_ssaa(
    tris: np.ndarray,
    cols: np.ndarray,
    ref_pos: tuple[float, float, float],
    proj_dy: float,
    yaw: float,
    view: np.ndarray,
    fov_deg: float,
    width: int,
    height: int,
    sprite_size: int,
    ssaa: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Bake an SSAA RGB-D impostor sprite `(rgb_u8, alpha_f16, rel_z_f16, d_ref)`."""
    rx, ry, rz = ref_pos
    w_tris = transform_tris_yaw(tris, rx, ry, rz, yaw)
    cx_ref, cy_ref, d_ref = project_point_np(rx, ry + proj_dy, rz, view, fov_deg, width, height)

    s = int(sprite_size)
    hi = s * ssaa
    x_off = cx_ref - 0.5 * float(s)
    y_off = cy_ref - 0.5 * float(s)

    img_hi = np.zeros((hi, hi, 3), dtype=np.uint8)
    z_hi = np.full((hi, hi), np.inf, dtype=np.float32)
    rasterize_triangles_onto(
        img_hi,
        z_hi,
        [w_tris],
        [cols],
        view,
        fov_deg,
        full_width=width,
        full_height=height,
        x_offset=x_off,
        y_offset=y_off,
        scale_res=float(ssaa),
    )

    hit = np.isfinite(z_hi)
    hit_blk = hit.reshape(s, ssaa, s, ssaa)
    alpha = hit_blk.mean(axis=(1, 3)).astype(np.float16)

    # Foreground-only RGB average to avoid dark fringe halos at object silhouettes
    cnt = hit_blk.sum(axis=(1, 3))
    rgb_fg = (
        (img_hi.astype(np.float32) * hit[:, :, None])
        .reshape(s, ssaa, s, ssaa, 3)
        .sum(axis=(1, 3))
    )
    rgb_fg = np.where(cnt[:, :, None] > 0, rgb_fg / np.maximum(cnt[:, :, None], 1.0), 0.0)
    rgb_u8 = np.round(np.clip(rgb_fg, 0.0, 255.0)).astype(np.uint8)

    # Covered-min relative depth (pixels with no hit get sentinel +100.0)
    rel_hi = np.where(hit, z_hi - float(d_ref), 100.0)
    rel_z = rel_hi.reshape(s, ssaa, s, ssaa).min(axis=(1, 3)).astype(np.float16)
    return rgb_u8, alpha, rel_z, float(d_ref)


def _draw_progress_bar_np(
    img: np.ndarray,
    bx: float,
    by: float,
    bz: float,
    ratio: float,
    col: tuple[int, int, int],
    view: np.ndarray,
    fov_deg: float,
) -> None:
    h, w = img.shape[:2]
    px_f, py_f, depth = project_point_np(bx, by, bz, view, fov_deg, w, h)
    if depth <= 0.15:
        return
    px, py = int(px_f), int(py_f)
    bw = max(12, int(w * 0.075))
    bh = max(4, int(h * 0.020))
    x0 = max(0, min(w - bw, px - bw // 2))
    y0 = max(0, min(h - bh, py - bh // 2))
    img[y0 : y0 + bh, x0 : x0 + bw] = (20, 25, 35)
    fill_w = max(1, int(round((bw - 2) * max(0.0, min(1.0, ratio)))))
    img[y0 + 1 : y0 + bh - 1, x0 + 1 : min(x0 + bw - 1, x0 + 1 + fill_w)] = col


def render_exact_ssaa_reference(
    state: Any,
    width: int = 256,
    height: int = 256,
    *,
    square_tight_crop: bool = True,
    ssaa: int = 4,
    burn_grace_sec: float = 2.8,
) -> np.ndarray:
    """Render an exact full-triangle 4x4 SSAA RGB ground-truth frame from a `JaxKitchenState`."""
    mesh_lib = get_mesh_library()
    view = look_at(
        np.array(FIXED_CAMERA_EYE, dtype=np.float32),
        np.array(FIXED_CAMERA_TARGET, dtype=np.float32),
    )
    fov_deg = compute_camera_fov(width, height, square_tight_crop=square_tight_crop)

    tris_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []

    def add_mesh(mkey: str, x: float, y: float, z: float, yaw: float = 0.0) -> None:
        if mkey not in mesh_lib:
            return
        bt, bc = mesh_lib[mkey]
        tris_list.append(transform_tris_yaw(bt, x, y, z, yaw))
        cols_list.append(bc)

    st_t, st_c = mesh_lib["static_kitchen"]
    tris_list.append(st_t)
    cols_list.append(st_c)

    cx = float(state.chef_x)
    cz = float(state.chef_z)
    cyaw = float(state.chef_yaw)
    add_mesh("chef", cx, 0.0, cz, cyaw)

    slot_types = np.asarray(state.slot_type)
    food_tokens = np.asarray(state.food_token)
    food_preps = np.asarray(state.food_prep)
    food_washed = np.asarray(state.food_washed)
    food_work = np.asarray(state.food_work_prog)
    vessel_kinds = np.asarray(state.vessel_kind)
    vessel_contents = np.asarray(state.vessel_contents)
    vessel_counts = np.asarray(state.vessel_count)
    vessel_results = np.asarray(state.vessel_result)
    vessel_cook_t = np.asarray(state.vessel_cook_time)
    vessel_target_t = np.asarray(state.vessel_target_time)
    vessel_overcook = np.asarray(state.vessel_overcook)
    vessel_states = np.asarray(state.vessel_state)
    vessel_dirty = np.asarray(state.vessel_dirty)
    vessel_wash = np.asarray(state.vessel_wash_prog)
    vessel_lid = np.asarray(state.vessel_lid_closed)
    plate_items = np.asarray(state.plate_items)
    plate_counts = np.asarray(state.plate_count)
    plate_dish = np.asarray(state.plate_dish_idx)
    hide_contents = bool(state.hide_vessel_contents)

    bars: list[tuple[float, float, float, float, tuple[int, int, int]]] = []
    vessel_names = ("pan", "saucepan", "pot", "oven_tray")

    for sidx in list(ACTIVE_STATION_INDICES) + [HELD_SLOT]:
        stype = int(slot_types[sidx])
        if stype == 0:
            continue
        is_held = sidx == HELD_SLOT
        if is_held:
            sx = cx - float(np.sin(cyaw)) * 0.45
            sz = cz - float(np.cos(cyaw)) * 0.45
            sy = 0.56
        else:
            st = KITCHEN_STATIONS[sidx]
            sx, sz = st.x, st.z
            sy = 0.80 if sidx == SINK_IDX else 0.90

        if stype == SLOT_FOOD:
            tok = ID_TO_TOKEN[int(food_tokens[sidx])]
            prep = PREP_NAMES[int(food_preps[sidx])]
            add_mesh(resolve_food_mesh_key(tok, prep=prep, washed=bool(food_washed[sidx])), sx, sy, sz)
            if not is_held and float(food_work[sidx]) > 0.0:
                bars.append((sx, 1.25, sz, float(food_work[sidx]), (56, 189, 248)))
        elif stype == SLOT_PLATE:
            pdish = int(plate_dish[sidx])
            if pdish >= 0:
                add_mesh(RECIPES[DISH_IDS[pdish]].visual_model, sx, sy, sz)
            else:
                add_mesh("plate_empty", sx, sy, sz)
                for k in range(int(plate_counts[sidx])):
                    ptok = ID_TO_TOKEN[int(plate_items[sidx, k])]
                    add_mesh(resolve_food_mesh_key(ptok), sx, sy + 0.036 + k * 0.045, sz)
        elif stype == SLOT_VESSEL:
            vk = int(vessel_kinds[sidx])
            vname = vessel_names[vk]
            if vk <= VESSEL_POT:
                add_mesh(f"vessel_{vname}", sx, sy, sz)
                if bool(vessel_dirty[sidx]):
                    add_mesh(f"vessel_dirty_ring_{vname}", sx, sy, sz)

            opaque = vk in (VESSEL_POT, VESSEL_SAUCEPAN, VESSEL_OVEN_TRAY)
            masked = hide_contents and bool(vessel_lid[sidx]) and opaque
            if masked:
                add_mesh("oven_shutter" if vk == VESSEL_OVEN_TRAY else f"lid_{vname}", sx, sy, sz)
            else:
                dy_c = {VESSEL_POT: 0.19, VESSEL_SAUCEPAN: 0.11, VESSEL_PAN: 0.045, VESSEL_OVEN_TRAY: 0.02}[vk]
                fy = sy + dy_c
                vs = int(vessel_states[sidx])
                vres = int(vessel_results[sidx])
                if vs in (VSTATE_COOKED, VSTATE_BURNT) and vres != TOKEN_NONE:
                    r_prep = "burnt" if vs == VSTATE_BURNT else "cooked"
                    add_mesh(resolve_food_mesh_key(ID_TO_TOKEN[vres], prep=r_prep), sx, fy, sz)
                else:
                    vcnt = int(vessel_counts[sidx])
                    spread = 0.070 if vk == VESSEL_SAUCEPAN else (0.11 if vk == VESSEL_OVEN_TRAY else 0.082)
                    for k in range(min(vcnt, MAX_VESSEL_CONTENTS)):
                        ctok = ID_TO_TOKEN[int(vessel_contents[sidx, k])]
                        ox = 0.0 if vcnt == 1 else _QUADRANT_OFFSETS[k][0] * spread
                        oz = 0.0 if vcnt == 1 else _QUADRANT_OFFSETS[k][1] * spread
                        add_mesh(resolve_food_mesh_key(ctok), sx + ox, fy, sz + oz)

                if not is_held:
                    if vs == VSTATE_COOKING and float(vessel_target_t[sidx]) > 0.0:
                        bars.append((sx, 1.35, sz, min(1.0, float(vessel_cook_t[sidx]) / float(vessel_target_t[sidx])), (34, 197, 94)))
                    elif vs == VSTATE_COOKED:
                        bars.append((sx, 1.35, sz, max(0.0, 1.0 - float(vessel_overcook[sidx]) / burn_grace_sec), (250, 204, 21)))
                    elif vs == VSTATE_BURNT:
                        bars.append((sx, 1.35, sz, 1.0, (239, 68, 68)))
                    elif bool(vessel_dirty[sidx]) and float(vessel_wash[sidx]) > 0.0:
                        bars.append((sx, 1.35, sz, float(vessel_wash[sidx]), (56, 189, 248)))

    img_hi = np.empty((height * ssaa, width * ssaa, 3), dtype=np.uint8)
    img_hi[:, :] = (210, 224, 238)
    z_hi = np.full((height * ssaa, width * ssaa), np.inf, dtype=np.float32)
    rasterize_triangles_onto(
        img_hi,
        z_hi,
        tris_list,
        cols_list,
        view,
        fov_deg,
        full_width=width,
        full_height=height,
        scale_res=float(ssaa),
    )
    img = downsample_ssaa(img_hi, ssaa)

    for bx, by, bz, ratio, col in bars:
        _draw_progress_bar_np(img, bx, by, bz, ratio, col, view, fov_deg)

    # Order card (top-left)
    card_size = max(20, int(round(min(width, height) * 0.20)))
    thumbs = bake_dish_thumbnails_ssaa(mesh_lib, card_size, ssaa=ssaa)
    c_idx = int(np.asarray(state.courses)[min(int(state.course_index), int(state.num_courses) - 1)])
    thumb = thumbs[max(0, min(NUM_BASE_RECIPES - 1, c_idx))]

    pad = max(3, int(height * 0.015))
    bar_h = max(4, int(height * 0.022))
    card_w = card_size + 2
    card_h = card_size + bar_h + 4
    if pad + card_h < height and pad + card_w < width:
        img[pad : pad + card_h, pad : pad + card_w] = (245, 158, 11)
        img[pad + 1 : pad + 1 + card_size, pad + 1 : pad + 1 + card_size] = thumb
        max_s = max(float(state.max_steps), 1.0)
        t_ratio = max(0.0, min(1.0, 1.0 - float(state.step_count) / max_s))
        bar_y0 = pad + 2 + card_size
        bar_y1 = pad + card_h - 1
        img[bar_y0:bar_y1, pad + 1 : pad + 1 + card_size] = (30, 41, 59)
        fill_tw = int(round(card_size * t_ratio))
        if fill_tw > 0:
            t_col = (34, 197, 94) if t_ratio > 0.35 else (239, 68, 68)
            img[bar_y0:bar_y1, pad + 1 : pad + 1 + fill_tw] = t_col

    return img
