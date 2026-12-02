"""Pure-JAX 4x4 SSAA perspective-scaled 3D RGB-D impostor renderer for GPU/TPU."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from .mesh_atlas import JaxRenderAtlas
from .state import JaxKitchenState
from .tokens import (
    ACTIVE_SLOT_INDICES,
    ACTIVE_STATION_INDICES,
    HELD_SLOT,
    MAX_PLATE_ITEMS,
    MAX_VESSEL_CONTENTS,
    NUM_STATIONS,
    PREP_BURNT,
    PREP_COOKED,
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
    JaxTables,
    get_jax_tables,
)

MAX_PROP_INSTANCES = 48
NUM_ACTIVE_SLOTS = len(ACTIVE_SLOT_INDICES)  # 10 active stations + HELD_SLOT
NUM_ACTIVE_STATIONS = len(ACTIVE_STATION_INDICES)

_QUADRANT_OFFSETS = jnp.array(
    [
        [-1.0, -1.0],
        [1.0, -1.0],
        [-1.0, 1.0],
        [1.0, 1.0],
    ],
    dtype=jnp.float32,
)


def _project_point_float(
    x: jax.Array,
    y: jax.Array,
    z: jax.Array,
    atlas: JaxRenderAtlas,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    p = jnp.array([x, y, z, 1.0], dtype=jnp.float32)
    cam = atlas.view @ p
    valid = cam[2] < -0.15
    depth = jnp.maximum(-cam[2], 1e-4)
    sx = (((cam[0] * (atlas.f_val / atlas.aspect)) / depth) + 1.0) * 0.5 * atlas.width
    sy = (1.0 - (cam[1] * atlas.f_val) / depth) * 0.5 * atlas.height
    return sx, sy, depth, valid


def _collect_draw_calls(
    state: JaxKitchenState,
    atlas: JaxRenderAtlas,
    tables: JaxTables,
    burn_grace_sec: float = 2.8,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Collect unified dynamic prop/dish draw calls and active-station progress bars."""
    mesh_ids = jnp.zeros((MAX_PROP_INSTANCES,), dtype=jnp.int32)
    pos = jnp.zeros((MAX_PROP_INSTANCES, 3), dtype=jnp.float32)
    count = jnp.int32(0)

    def push_prop(
        m_arr: jax.Array,
        p_arr: jax.Array,
        cnt: jax.Array,
        cond: jax.Array,
        mid: jax.Array,
        px: jax.Array,
        py: jax.Array,
        pz: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        do_push = cond & (mid > 0) & (cnt < MAX_PROP_INSTANCES)
        idx = jnp.minimum(cnt, MAX_PROP_INSTANCES - 1)
        m_arr = jnp.where(do_push, m_arr.at[idx].set(mid), m_arr)
        p_arr = jnp.where(do_push, p_arr.at[idx].set(jnp.array([px, py, pz], dtype=jnp.float32)), p_arr)
        cnt = jnp.where(do_push, cnt + 1, cnt)
        return m_arr, p_arr, cnt

    bar_pos = jnp.zeros((NUM_ACTIVE_STATIONS, 3), dtype=jnp.float32)
    bar_ratio = jnp.zeros((NUM_ACTIVE_STATIONS,), dtype=jnp.float32)
    bar_col = jnp.zeros((NUM_ACTIVE_STATIONS, 3), dtype=jnp.uint8)
    bar_active = jnp.zeros((NUM_ACTIVE_STATIONS,), dtype=bool)

    active_slots = jnp.array(ACTIVE_SLOT_INDICES, dtype=jnp.int32)
    hx = state.chef_x - jnp.sin(state.chef_yaw) * 0.45
    hz = state.chef_z - jnp.cos(state.chef_yaw) * 0.45

    def slot_body(i: jax.Array, carry: tuple) -> tuple:
        m_arr, p_arr, cnt, bp, br, bc, ba = carry
        slot_idx = active_slots[i]
        stype = state.slot_type[slot_idx]
        is_held = slot_idx == HELD_SLOT
        sx = jnp.where(is_held, hx, tables.station_pos[jnp.minimum(slot_idx, NUM_STATIONS - 1), 0])
        sz = jnp.where(is_held, hz, tables.station_pos[jnp.minimum(slot_idx, NUM_STATIONS - 1), 1])
        sy = jnp.where(is_held, jnp.float32(0.56), jnp.where(slot_idx == SINK_IDX, jnp.float32(0.80), jnp.float32(0.90)))

        # Food item
        is_food = stype == SLOT_FOOD
        f_mid = atlas.food_mesh_lut[
            state.food_token[slot_idx],
            jnp.clip(state.food_prep[slot_idx], 0, 4),
            state.food_washed[slot_idx].astype(jnp.int32),
        ]
        m_arr, p_arr, cnt = push_prop(m_arr, p_arr, cnt, is_food, f_mid, sx, sy, sz)

        # Plate & finished dish
        is_plate = stype == SLOT_PLATE
        pd_idx = state.plate_dish_idx[slot_idx]
        is_finished = is_plate & (pd_idx >= 0)
        is_unfinished = is_plate & (pd_idx < 0)
        d_mid = atlas.dish_mesh_ids[jnp.clip(pd_idx, 0, 12)]
        m_arr, p_arr, cnt = push_prop(m_arr, p_arr, cnt, is_finished, d_mid, sx, sy, sz)
        m_arr, p_arr, cnt = push_prop(
            m_arr, p_arr, cnt, is_unfinished, jnp.int32(atlas.plate_empty_mesh_id), sx, sy, sz
        )

        pcount = state.plate_count[slot_idx]

        def plate_item_body(k: jax.Array, p_carry: tuple) -> tuple:
            pm, pp, pc = p_carry
            tok = state.plate_items[slot_idx, k]
            p_mid = atlas.vessel_content_mesh_lut[tok]
            iy = sy + jnp.float32(0.036) + k.astype(jnp.float32) * jnp.float32(0.045)
            return push_prop(pm, pp, pc, is_unfinished & (k < pcount), p_mid, sx, iy, sz)

        m_arr, p_arr, cnt = jax.lax.fori_loop(0, MAX_PLATE_ITEMS, plate_item_body, (m_arr, p_arr, cnt))

        # Vessel, dirty ring, optional lid, result or quadrant ingredients
        is_vessel = stype == SLOT_VESSEL
        vk = state.vessel_kind[slot_idx]
        has_body = is_vessel & (vk <= VESSEL_POT)
        v_mid = atlas.vessel_mesh_ids[jnp.clip(vk, 0, 3)]
        m_arr, p_arr, cnt = push_prop(m_arr, p_arr, cnt, has_body, v_mid, sx, sy, sz)

        is_dirty = has_body & state.vessel_dirty[slot_idx]
        d_mid_v = atlas.vessel_dirty_mesh_ids[jnp.clip(vk, 0, 3)]
        m_arr, p_arr, cnt = push_prop(m_arr, p_arr, cnt, is_dirty, d_mid_v, sx, sy, sz)

        opaque = (vk == VESSEL_POT) | (vk == VESSEL_SAUCEPAN) | (vk == VESSEL_OVEN_TRAY)
        masked = state.hide_vessel_contents & state.vessel_lid_closed[slot_idx] & opaque
        lid_mid = atlas.lid_mesh_ids[jnp.clip(vk, 0, 3)]
        m_arr, p_arr, cnt = push_prop(m_arr, p_arr, cnt, is_vessel & masked, lid_mid, sx, sy, sz)

        vres = state.vessel_result[slot_idx]
        vcount = state.vessel_count[slot_idx]
        vs = state.vessel_state[slot_idx]
        dy_c = jnp.where(
            vk == VESSEL_POT,
            jnp.float32(0.19),
            jnp.where(vk == VESSEL_SAUCEPAN, jnp.float32(0.11), jnp.where(vk == VESSEL_PAN, jnp.float32(0.045), jnp.float32(0.02))),
        )
        fy = sy + dy_c

        is_res_shown = is_vessel & (~masked) & ((vs == VSTATE_COOKED) | (vs == VSTATE_BURNT)) & (vres != TOKEN_NONE)
        res_prep = jnp.where(vs == VSTATE_BURNT, PREP_BURNT, PREP_COOKED)
        res_mid = atlas.food_mesh_lut[vres, res_prep, 0]
        m_arr, p_arr, cnt = push_prop(m_arr, p_arr, cnt, is_res_shown, res_mid, sx, fy, sz)

        show_contents = is_vessel & (~masked) & (~is_res_shown) & (vcount > 0)
        spread = jnp.where(
            vk == VESSEL_SAUCEPAN,
            jnp.float32(0.070),
            jnp.where(vk == VESSEL_OVEN_TRAY, jnp.float32(0.11), jnp.float32(0.082)),
        )

        def vessel_content_body(k: jax.Array, vc_carry: tuple) -> tuple:
            vm, vp, vc = vc_carry
            tok = state.vessel_contents[slot_idx, k]
            c_mid = atlas.vessel_content_mesh_lut[tok]
            ox = jnp.where(vcount == 1, jnp.float32(0.0), _QUADRANT_OFFSETS[k, 0] * spread)
            oz = jnp.where(vcount == 1, jnp.float32(0.0), _QUADRANT_OFFSETS[k, 1] * spread)
            return push_prop(vm, vp, vc, show_contents & (k < vcount), c_mid, sx + ox, fy, sz + oz)

        m_arr, p_arr, cnt = jax.lax.fori_loop(
            0, MAX_VESSEL_CONTENTS, vessel_content_body, (m_arr, p_arr, cnt)
        )

        # Progress bar (only for the 10 active station slots, i < NUM_ACTIVE_STATIONS)
        b_idx = jnp.minimum(i, NUM_ACTIVE_STATIONS - 1)
        t_cook = state.vessel_target_time[slot_idx]
        cook_ratio = jnp.where(t_cook > 0.0, jnp.minimum(1.0, state.vessel_cook_time[slot_idx] / jnp.maximum(t_cook, 1e-6)), 0.0)
        burn_ratio = jnp.minimum(1.0, state.vessel_overcook[slot_idx] / jnp.maximum(jnp.float32(burn_grace_sec), 1e-6))
        wash_p = state.vessel_wash_prog[slot_idx]
        work_p = state.food_work_prog[slot_idx]

        v_unmasked = (~is_held) & is_vessel & (~masked)
        show_cook = v_unmasked & (vs == VSTATE_COOKING)
        show_cooked = v_unmasked & (vs == VSTATE_COOKED)
        show_burnt = v_unmasked & (vs == VSTATE_BURNT)
        show_wash = v_unmasked & (~show_cook) & (~show_cooked) & (~show_burnt) & state.vessel_dirty[slot_idx] & (wash_p > 0.0)
        show_work = (~is_held) & is_food & (work_p > 0.0)

        any_bar = show_cook | show_cooked | show_burnt | show_wash | show_work
        b_y = jnp.where(show_work, jnp.float32(1.25), jnp.float32(1.35))
        b_ratio = jnp.where(
            show_cook,
            cook_ratio,
            jnp.where(
                show_cooked,
                1.0 - burn_ratio,
                jnp.where(show_burnt, jnp.float32(1.0), jnp.where(show_wash, wash_p, work_p)),
            ),
        )
        b_col = jnp.where(
            show_cook,
            jnp.array([34, 197, 94], dtype=jnp.uint8),
            jnp.where(
                show_cooked,
                jnp.array([250, 204, 21], dtype=jnp.uint8),
                jnp.where(
                    show_burnt,
                    jnp.array([239, 68, 68], dtype=jnp.uint8),
                    jnp.array([56, 189, 248], dtype=jnp.uint8),
                ),
            ),
        )
        bp = jnp.where(~is_held, bp.at[b_idx].set(jnp.array([sx, b_y, sz], dtype=jnp.float32)), bp)
        br = jnp.where(~is_held, br.at[b_idx].set(b_ratio), br)
        bc = jnp.where(~is_held, bc.at[b_idx].set(b_col), bc)
        ba = jnp.where(~is_held, ba.at[b_idx].set(any_bar), ba)

        return (m_arr, p_arr, cnt, bp, br, bc, ba)

    return jax.lax.fori_loop(
        0,
        NUM_ACTIVE_SLOTS,
        slot_body,
        (mesh_ids, pos, count, bar_pos, bar_ratio, bar_col, bar_active),
    )


def _composite_sprite_rgbd(
    img_pad: jax.Array,
    zbuf_pad: jax.Array,
    sp_rgb: jax.Array,
    sp_alpha: jax.Array,
    sp_rel_z: jax.Array,
    d_ref: jax.Array,
    inst_pos: jax.Array,
    proj_dy: float,
    atlas: JaxRenderAtlas,
    patch_size: int,
) -> tuple[jax.Array, jax.Array]:
    """Perspective-scaled alpha-weighted bilinear RGB-D sprite composite onto P x P patch."""
    cx_f, cy_f, d_inst, _ = _project_point_float(inst_pos[0], inst_pos[1] + proj_dy, inst_pos[2], atlas)
    P = int(patch_size)
    M = int(atlas.pad_margin)
    S = int(sp_rgb.shape[0])

    cx_i = jnp.floor(cx_f).astype(jnp.int32)
    cy_i = jnp.floor(cy_f).astype(jnp.int32)
    x0 = jnp.clip(cx_i + M - (P // 2), 0, atlas.width + 2 * M - P)
    y0 = jnp.clip(cy_i + M - (P // 2), 0, atlas.height + 2 * M - P)

    sub_img = jax.lax.dynamic_slice(img_pad, (y0, x0, 0), (P, P, 3))
    sub_z = jax.lax.dynamic_slice(zbuf_pad, (y0, x0), (P, P))

    gx = (x0 - M).astype(jnp.float32) + jnp.arange(P, dtype=jnp.float32)[None, :] + jnp.float32(0.5)
    gy = (y0 - M).astype(jnp.float32) + jnp.arange(P, dtype=jnp.float32)[:, None] + jnp.float32(0.5)

    scale = d_ref / jnp.maximum(d_inst, jnp.float32(1e-4))
    inv_scale = jnp.float32(1.0) / jnp.maximum(scale, jnp.float32(1e-4))
    u = (gx - cx_f) * inv_scale + jnp.float32(0.5 * S - 0.5)
    v = (gy - cy_f) * inv_scale + jnp.float32(0.5 * S - 0.5)

    in_bounds = (u >= -0.5) & (u <= float(S) - 0.5) & (v >= -0.5) & (v <= float(S) - 0.5)

    u0 = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, S - 1)
    v0 = jnp.clip(jnp.floor(v).astype(jnp.int32), 0, S - 1)
    u1 = jnp.clip(u0 + 1, 0, S - 1)
    v1 = jnp.clip(v0 + 1, 0, S - 1)
    wx = jnp.clip(u - u0.astype(jnp.float32), 0.0, 1.0)
    wy = jnp.clip(v - v0.astype(jnp.float32), 0.0, 1.0)

    w00 = (1.0 - wx) * (1.0 - wy)
    w01 = wx * (1.0 - wy)
    w10 = (1.0 - wx) * wy
    w11 = wx * wy

    a00 = sp_alpha[v0, u0].astype(jnp.float32)
    a01 = sp_alpha[v0, u1].astype(jnp.float32)
    a10 = sp_alpha[v1, u0].astype(jnp.float32)
    a11 = sp_alpha[v1, u1].astype(jnp.float32)

    alpha_s = w00 * a00 + w01 * a01 + w10 * a10 + w11 * a11

    c00 = sp_rgb[v0, u0].astype(jnp.float32)
    c01 = sp_rgb[v0, u1].astype(jnp.float32)
    c10 = sp_rgb[v1, u0].astype(jnp.float32)
    c11 = sp_rgb[v1, u1].astype(jnp.float32)

    wa00 = (w00 * a00)[:, :, None]
    wa01 = (w01 * a01)[:, :, None]
    wa10 = (w10 * a10)[:, :, None]
    wa11 = (w11 * a11)[:, :, None]
    rgb_s = (wa00 * c00 + wa01 * c01 + wa10 * c10 + wa11 * c11) / jnp.maximum(alpha_s[:, :, None], jnp.float32(1e-5))

    # Covered-min relative depth (ignoring transparent texels)
    rz00 = jnp.where(a00 > 0.05, sp_rel_z[v0, u0].astype(jnp.float32), jnp.float32(100.0))
    rz01 = jnp.where(a01 > 0.05, sp_rel_z[v0, u1].astype(jnp.float32), jnp.float32(100.0))
    rz10 = jnp.where(a10 > 0.05, sp_rel_z[v1, u0].astype(jnp.float32), jnp.float32(100.0))
    rz11 = jnp.where(a11 > 0.05, sp_rel_z[v1, u1].astype(jnp.float32), jnp.float32(100.0))
    rel_z_s = jnp.minimum(jnp.minimum(rz00, rz01), jnp.minimum(rz10, rz11))
    pix_z = d_inst + rel_z_s

    z_pass = (alpha_s > 0.02) & (pix_z < sub_z + jnp.float32(0.025))
    eff_a = jnp.where(in_bounds & z_pass, alpha_s, jnp.float32(0.0))

    new_sub_img = eff_a[:, :, None] * rgb_s + (jnp.float32(1.0) - eff_a[:, :, None]) * sub_img
    new_sub_z = jnp.where(eff_a > 0.45, jnp.minimum(sub_z, pix_z), sub_z)

    img_pad = jax.lax.dynamic_update_slice(img_pad, new_sub_img, (y0, x0, 0))
    zbuf_pad = jax.lax.dynamic_update_slice(zbuf_pad, new_sub_z, (y0, x0))
    return img_pad, zbuf_pad


def _draw_progress_bars(
    img: jax.Array,
    bar_pos: jax.Array,
    bar_ratio: jax.Array,
    bar_col: jax.Array,
    bar_active: jax.Array,
    atlas: JaxRenderAtlas,
) -> jax.Array:
    bw = max(12, int(atlas.width * 0.075))
    bh = max(4, int(atlas.height * 0.020))
    dark_col = jnp.array([20, 25, 35], dtype=jnp.uint8)

    def bar_body(i: jax.Array, cur_img: jax.Array) -> jax.Array:
        def _draw_one(im: jax.Array) -> jax.Array:
            px_f, py_f, _, ok = _project_point_float(bar_pos[i, 0], bar_pos[i, 1], bar_pos[i, 2], atlas)
            px = px_f.astype(jnp.int32)
            py = py_f.astype(jnp.int32)
            x0 = jnp.clip(px - bw // 2, 0, atlas.width - bw)
            y0 = jnp.clip(py - bh // 2, 0, atlas.height - bh)
            fill_w = jnp.maximum(1, jnp.round((bw - 2) * jnp.clip(bar_ratio[i], 0.0, 1.0)).astype(jnp.int32))
            xs = jnp.arange(bw, dtype=jnp.int32)[None, :]
            ys = jnp.arange(bh, dtype=jnp.int32)[:, None]
            in_fill = (ys >= 1) & (ys < bh - 1) & (xs >= 1) & (xs < jnp.minimum(bw - 1, 1 + fill_w))
            drawn = jnp.where(in_fill[:, :, None], bar_col[i][None, None, :], dark_col[None, None, :])
            updated = jax.lax.dynamic_update_slice(im, drawn, (y0, x0, 0))
            return jnp.where(ok, updated, im)

        return jax.lax.cond(bar_active[i], _draw_one, lambda im: im, cur_img)

    return jax.lax.fori_loop(0, NUM_ACTIVE_STATIONS, bar_body, img)


def _draw_order_card(img: jax.Array, state: JaxKitchenState, atlas: JaxRenderAtlas) -> jax.Array:
    th, tw = int(atlas.dish_thumbs.shape[1]), int(atlas.dish_thumbs.shape[2])
    pad = max(3, int(atlas.height * 0.015))
    bar_h = max(4, int(atlas.height * 0.022))
    card_w = tw + 2
    card_h = th + bar_h + 4
    if pad + card_h >= atlas.height or pad + card_w >= atlas.width:
        return img

    course_dish_idx = state.courses[jnp.minimum(state.course_index, state.num_courses - 1)]
    thumb = atlas.dish_thumbs[jnp.clip(course_dish_idx, 0, 12)]

    max_s = jnp.maximum(state.max_steps.astype(jnp.float32), 1.0)
    t_ratio = jnp.clip(1.0 - state.step_count.astype(jnp.float32) / max_s, 0.0, 1.0)
    fill_tw = jnp.round(tw * t_ratio).astype(jnp.int32)
    t_col = jnp.where(
        t_ratio > 0.35,
        jnp.array([34, 197, 94], dtype=jnp.uint8),
        jnp.array([239, 68, 68], dtype=jnp.uint8),
    )

    card = jnp.full((card_h, card_w, 3), jnp.array([245, 158, 11], dtype=jnp.uint8), dtype=jnp.uint8)
    card = card.at[1 : 1 + th, 1 : 1 + tw].set(thumb)

    bar_row_h = card_h - 1 - (2 + th)
    xs = jnp.arange(tw, dtype=jnp.int32)[None, :]
    bar_patch = jnp.where(
        (xs < fill_tw)[:, :, None],
        t_col[None, None, :],
        jnp.array([30, 41, 59], dtype=jnp.uint8)[None, None, :],
    )
    bar_patch = jnp.broadcast_to(bar_patch, (bar_row_h, tw, 3))
    card = card.at[2 + th : card_h - 1, 1 : 1 + tw].set(bar_patch)
    return img.at[pad : pad + card_h, pad : pad + card_w].set(card)


def render_rgb_jax(
    state: JaxKitchenState,
    atlas: JaxRenderAtlas,
    burn_grace_sec: float = 2.8,
) -> jax.Array:
    """Render fixed-camera uint8[H, W, 3] observation completely inside JAX/XLA."""
    tables = get_jax_tables()
    mesh_ids, pos, count, bar_pos, bar_ratio, bar_col, bar_active = _collect_draw_calls(
        state, atlas, tables, burn_grace_sec=burn_grace_sec
    )

    img_pad = atlas.static_bg_rgb_pad
    zbuf_pad = atlas.static_bg_zbuf_pad

    # 1. Dynamic station & held props / foods / cookware / plates / dishes
    def prop_cond(carry: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        i, _, _ = carry
        return i < count

    def prop_body(carry: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
        i, im_p, zb_p = carry
        mid = mesh_ids[i]
        p_i = pos[i]
        zb = jnp.clip(jnp.round((p_i[2] + jnp.float32(2.0)) * jnp.float32(0.5)).astype(jnp.int32), 0, 2)
        im_p, zb_p = _composite_sprite_rgbd(
            im_p,
            zb_p,
            atlas.prop_rgb[mid, zb],
            atlas.prop_alpha[mid, zb],
            atlas.prop_rel_z[mid, zb],
            atlas.prop_d_ref[zb],
            p_i,
            0.14,
            atlas,
            patch_size=atlas.prop_sprite_size,
        )
        return (i + 1, im_p, zb_p)

    _, img_pad, zbuf_pad = jax.lax.while_loop(prop_cond, prop_body, (jnp.int32(0), img_pad, zbuf_pad))

    # 2. Dedicated 4x4 SSAA 8-yaw Chef pass
    chef_pos = jnp.array([state.chef_x, 0.0, state.chef_z], dtype=jnp.float32)
    yaw_idx = jnp.round(state.chef_yaw / jnp.float32(math.pi / 4.0)).astype(jnp.int32) % 8
    chef_zb = jnp.clip(jnp.round((state.chef_z + jnp.float32(1.1)) / jnp.float32(1.1)).astype(jnp.int32), 0, 2)
    img_pad, zbuf_pad = _composite_sprite_rgbd(
        img_pad,
        zbuf_pad,
        atlas.chef_rgb[yaw_idx, chef_zb],
        atlas.chef_alpha[yaw_idx, chef_zb],
        atlas.chef_rel_z[yaw_idx, chef_zb],
        atlas.chef_d_ref[chef_zb],
        chef_pos,
        0.65,
        atlas,
        patch_size=atlas.chef_sprite_size,
    )

    M = atlas.pad_margin
    img = jnp.round(
        jnp.clip(img_pad[M : M + atlas.height, M : M + atlas.width], 0.0, 255.0)
    ).astype(jnp.uint8)
    img = _draw_progress_bars(img, bar_pos, bar_ratio, bar_col, bar_active, atlas)
    img = _draw_order_card(img, state, atlas)
    return img
