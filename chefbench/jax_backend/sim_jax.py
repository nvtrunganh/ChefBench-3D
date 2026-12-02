"""Pure-JAX deterministic 15 Hz kitchen simulation for ChefBench 3D."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from .prng_jax import (
    jax_splitmix32_randint,
    jax_splitmix32_uniform,
    seed_to_u32,
)
from .state import JaxKitchenState, JaxSimParams
from .tokens import (
    ARENA_MAX_X,
    ARENA_MAX_Z,
    ARENA_MIN_X,
    ARENA_MIN_Z,
    COOK_STATION_INDICES,
    COOKWARE_SLOT_OFFSET,
    HANDOVER_STATION_INDICES,
    HELD_SLOT,
    MAX_MILESTONES,
    MAX_PLATE_ITEMS,
    MAX_VESSEL_CONTENTS,
    METRIC_BURN,
    METRIC_CHOPS,
    METRIC_DIRTY_BLOCK,
    METRIC_DISHES_SERVED,
    METRIC_MILESTONES,
    METRIC_WASHES,
    METRIC_WRONG_SERVE,
    NUM_METRICS,
    NUM_SLOTS,
    OVEN_IDX,
    PREP_BURNT,
    PREP_CHOPPED,
    PREP_COOKED,
    PREP_RAW,
    PREP_WORKED,
    SENTINEL_TOKEN,
    SLOT_EMPTY,
    SLOT_FOOD,
    SLOT_PLATE,
    SLOT_VESSEL,
    ST_CHOP,
    ST_COUNTER,
    ST_OVEN,
    ST_SINK,
    ST_STOVE,
    TOKEN_BURNT_FOOD,
    TOKEN_NONE,
    TOKEN_WATER,
    VESSEL_OVEN_TRAY,
    VESSEL_PAN,
    VESSEL_POT,
    VESSEL_SAUCEPAN,
    VSTATE_BURNT,
    VSTATE_COOKED,
    VSTATE_COOKING,
    VSTATE_IDLE,
    JaxTables,
    compute_float32_step_threshold,
    get_jax_tables,
)


def _clamp_pos(x: jax.Array, z: jax.Array) -> tuple[jax.Array, jax.Array]:
    return (
        jnp.clip(x, ARENA_MIN_X, ARENA_MAX_X),
        jnp.clip(z, ARENA_MIN_Z, ARENA_MAX_Z),
    )


def _is_opaque_when_closed(vkind: jax.Array) -> jax.Array:
    return (vkind == VESSEL_POT) | (vkind == VESSEL_SAUCEPAN) | (vkind == VESSEL_OVEN_TRAY)


def _clear_slot(state: JaxKitchenState, idx: jax.Array | int) -> JaxKitchenState:
    return state.replace(
        slot_type=state.slot_type.at[idx].set(jnp.int8(SLOT_EMPTY)),
        food_token=state.food_token.at[idx].set(jnp.int32(TOKEN_NONE)),
        food_prep=state.food_prep.at[idx].set(jnp.int8(PREP_RAW)),
        food_washed=state.food_washed.at[idx].set(jnp.bool_(False)),
        food_work_prog=state.food_work_prog.at[idx].set(jnp.float32(0.0)),
        vessel_kind=state.vessel_kind.at[idx].set(jnp.int8(0)),
        vessel_contents=state.vessel_contents.at[idx].set(0),
        vessel_count=state.vessel_count.at[idx].set(jnp.int8(0)),
        vessel_result=state.vessel_result.at[idx].set(jnp.int32(TOKEN_NONE)),
        vessel_cook_time=state.vessel_cook_time.at[idx].set(jnp.float32(0.0)),
        vessel_target_time=state.vessel_target_time.at[idx].set(jnp.float32(0.0)),
        vessel_cook_threshold=state.vessel_cook_threshold.at[idx].set(jnp.float32(0.0)),
        vessel_overcook=state.vessel_overcook.at[idx].set(jnp.float32(0.0)),
        vessel_state=state.vessel_state.at[idx].set(jnp.int8(VSTATE_IDLE)),
        vessel_dirty=state.vessel_dirty.at[idx].set(jnp.bool_(False)),
        vessel_wash_prog=state.vessel_wash_prog.at[idx].set(jnp.float32(0.0)),
        vessel_lid_closed=state.vessel_lid_closed.at[idx].set(jnp.bool_(False)),
        plate_items=state.plate_items.at[idx].set(0),
        plate_count=state.plate_count.at[idx].set(jnp.int8(0)),
        plate_dish_idx=state.plate_dish_idx.at[idx].set(jnp.int32(-1)),
    )


def _copy_slot(state: JaxKitchenState, src: jax.Array | int, dst: jax.Array | int) -> JaxKitchenState:
    return state.replace(
        slot_type=state.slot_type.at[dst].set(state.slot_type[src]),
        food_token=state.food_token.at[dst].set(state.food_token[src]),
        food_prep=state.food_prep.at[dst].set(state.food_prep[src]),
        food_washed=state.food_washed.at[dst].set(state.food_washed[src]),
        food_work_prog=state.food_work_prog.at[dst].set(state.food_work_prog[src]),
        vessel_kind=state.vessel_kind.at[dst].set(state.vessel_kind[src]),
        vessel_contents=state.vessel_contents.at[dst].set(state.vessel_contents[src]),
        vessel_count=state.vessel_count.at[dst].set(state.vessel_count[src]),
        vessel_result=state.vessel_result.at[dst].set(state.vessel_result[src]),
        vessel_cook_time=state.vessel_cook_time.at[dst].set(state.vessel_cook_time[src]),
        vessel_target_time=state.vessel_target_time.at[dst].set(state.vessel_target_time[src]),
        vessel_cook_threshold=state.vessel_cook_threshold.at[dst].set(state.vessel_cook_threshold[src]),
        vessel_overcook=state.vessel_overcook.at[dst].set(state.vessel_overcook[src]),
        vessel_state=state.vessel_state.at[dst].set(state.vessel_state[src]),
        vessel_dirty=state.vessel_dirty.at[dst].set(state.vessel_dirty[src]),
        vessel_wash_prog=state.vessel_wash_prog.at[dst].set(state.vessel_wash_prog[src]),
        vessel_lid_closed=state.vessel_lid_closed.at[dst].set(state.vessel_lid_closed[src]),
        plate_items=state.plate_items.at[dst].set(state.plate_items[src]),
        plate_count=state.plate_count.at[dst].set(state.plate_count[src]),
        plate_dish_idx=state.plate_dish_idx.at[dst].set(state.plate_dish_idx[src]),
    )


def _move_slot(state: JaxKitchenState, src: jax.Array | int, dst: jax.Array | int) -> JaxKitchenState:
    return _clear_slot(_copy_slot(state, src, dst), src)


def _set_food_slot(
    state: JaxKitchenState,
    idx: jax.Array | int,
    token: jax.Array | int,
    prep: jax.Array | int,
    washed: jax.Array | bool = False,
) -> JaxKitchenState:
    cleared = _clear_slot(state, idx)
    return cleared.replace(
        slot_type=cleared.slot_type.at[idx].set(jnp.int8(SLOT_FOOD)),
        food_token=cleared.food_token.at[idx].set(jnp.int32(token)),
        food_prep=cleared.food_prep.at[idx].set(jnp.int8(prep)),
        food_washed=cleared.food_washed.at[idx].set(jnp.bool_(washed)),
    )


def _set_empty_plate_slot(state: JaxKitchenState, idx: jax.Array | int) -> JaxKitchenState:
    cleared = _clear_slot(state, idx)
    return cleared.replace(slot_type=cleared.slot_type.at[idx].set(jnp.int8(SLOT_PLATE)))


def _clear_vessel_contents(
    state: JaxKitchenState,
    idx: jax.Array | int,
    make_dirty: jax.Array | bool,
) -> JaxKitchenState:
    dirty = jnp.where(make_dirty, jnp.bool_(True), state.vessel_dirty[idx])
    wash_prog = jnp.where(make_dirty, jnp.float32(0.0), state.vessel_wash_prog[idx])
    return state.replace(
        vessel_contents=state.vessel_contents.at[idx].set(0),
        vessel_count=state.vessel_count.at[idx].set(jnp.int8(0)),
        vessel_result=state.vessel_result.at[idx].set(jnp.int32(TOKEN_NONE)),
        vessel_cook_time=state.vessel_cook_time.at[idx].set(jnp.float32(0.0)),
        vessel_target_time=state.vessel_target_time.at[idx].set(jnp.float32(0.0)),
        vessel_cook_threshold=state.vessel_cook_threshold.at[idx].set(jnp.float32(0.0)),
        vessel_overcook=state.vessel_overcook.at[idx].set(jnp.float32(0.0)),
        vessel_state=state.vessel_state.at[idx].set(jnp.int8(VSTATE_IDLE)),
        vessel_lid_closed=state.vessel_lid_closed.at[idx].set(jnp.bool_(False)),
        vessel_dirty=state.vessel_dirty.at[idx].set(dirty),
        vessel_wash_prog=state.vessel_wash_prog.at[idx].set(wash_prog),
    )


def _current_course_recipe_idx(state: JaxKitchenState) -> jax.Array:
    idx = jnp.minimum(state.course_index, state.num_courses - 1)
    return state.courses[idx]


def _grant_milestone(
    state: JaxKitchenState,
    token: jax.Array,
    tables: JaxTables,
) -> tuple[JaxKitchenState, jax.Array]:
    rec_idx = _current_course_recipe_idx(state)
    milestones = tables.recipe_milestones[rec_idx]  # (6,)
    matches = (token != TOKEN_NONE) & (milestones == token) & (~state.achieved_milestones)
    hit = jnp.any(matches)
    first_idx = jnp.argmax(matches)
    new_achieved = jnp.where(
        hit,
        state.achieved_milestones.at[first_idx].set(True),
        state.achieved_milestones,
    )
    new_metrics = jnp.where(
        hit,
        state.metrics.at[METRIC_MILESTONES].add(1),
        state.metrics,
    )
    rew = jnp.where(hit, jnp.float32(0.5), jnp.float32(0.0))
    return state.replace(achieved_milestones=new_achieved, metrics=new_metrics), rew


def _sorted_vessel_key(contents: jax.Array, count: jax.Array) -> jax.Array:
    """Convert padded insertion-order contents (4,) into sorted sentinel-padded key (4,)."""
    idxs = jnp.arange(MAX_VESSEL_CONTENTS, dtype=jnp.int32)
    masked = jnp.where(idxs < count, contents, jnp.int32(SENTINEL_TOKEN))
    return jnp.sort(masked)


def _is_valid_prefix(
    vkind: jax.Array,
    sorted_key: jax.Array,
    tables: JaxTables,
) -> jax.Array:
    vessel_match = tables.prefix_vessel == vkind
    ing_match = jnp.all(tables.prefix_ings == sorted_key[None, :], axis=1)
    return jnp.any(vessel_match & ing_match)


def _match_cook_rule(
    vkind: jax.Array,
    contents: jax.Array,
    count: jax.Array,
    tables: JaxTables,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    sorted_key = _sorted_vessel_key(contents, count)
    match = (tables.cook_rule_vessel == vkind) & jnp.all(
        tables.cook_rule_ings == sorted_key[None, :], axis=1
    )
    any_match = jnp.any(match)
    idx = jnp.argmax(match)
    res_id = jnp.where(any_match, tables.cook_rule_result[idx], jnp.int32(TOKEN_NONE))
    dur = jnp.where(any_match, tables.cook_rule_duration[idx], jnp.float32(0.0))
    thr = jnp.where(any_match, tables.cook_rule_threshold[idx], jnp.float32(0.0))
    return res_id, dur, thr


def _try_add_to_vessel(
    state: JaxKitchenState,
    vessel_slot: jax.Array | int,
    token: jax.Array,
    tables: JaxTables,
) -> tuple[JaxKitchenState, jax.Array]:
    vkind = state.vessel_kind[vessel_slot]
    vstate = state.vessel_state[vessel_slot]
    vdirty = state.vessel_dirty[vessel_slot]
    vcount = state.vessel_count[vessel_slot]
    vres = state.vessel_result[vessel_slot]
    vcontents = state.vessel_contents[vessel_slot]

    new_metrics = jnp.where(
        vdirty,
        state.metrics.at[METRIC_DIRTY_BLOCK].add(1),
        state.metrics,
    )
    state = state.replace(metrics=new_metrics)

    is_chain = (~vdirty) & (vstate == VSTATE_COOKED) & (vres != TOKEN_NONE)
    chain_contents = jnp.array([vres, token, 0, 0], dtype=jnp.int32)
    chain_key = _sorted_vessel_key(chain_contents, jnp.int32(2))
    chain_ok = is_chain & _is_valid_prefix(vkind, chain_key, tables)

    can_normal = (~vdirty) & (vstate != VSTATE_BURNT) & (~is_chain) & (vcount < MAX_VESSEL_CONTENTS)
    norm_idx = jnp.minimum(vcount, MAX_VESSEL_CONTENTS - 1)
    norm_contents = vcontents.at[norm_idx].set(token)
    norm_count = vcount + jnp.int8(1)
    norm_key = _sorted_vessel_key(norm_contents, norm_count)
    norm_ok = can_normal & _is_valid_prefix(vkind, norm_key, tables)

    ok = chain_ok | norm_ok
    final_contents = jnp.where(chain_ok, chain_contents, norm_contents)
    final_count = jnp.where(chain_ok, jnp.int8(2), norm_count)
    res_id, dur, thr = _match_cook_rule(vkind, final_contents, final_count, tables)

    updated = state.replace(
        vessel_contents=state.vessel_contents.at[vessel_slot].set(final_contents),
        vessel_count=state.vessel_count.at[vessel_slot].set(final_count),
        vessel_result=state.vessel_result.at[vessel_slot].set(res_id),
        vessel_cook_time=state.vessel_cook_time.at[vessel_slot].set(jnp.float32(0.0)),
        vessel_overcook=state.vessel_overcook.at[vessel_slot].set(jnp.float32(0.0)),
        vessel_target_time=state.vessel_target_time.at[vessel_slot].set(dur),
        vessel_cook_threshold=state.vessel_cook_threshold.at[vessel_slot].set(thr),
        vessel_state=state.vessel_state.at[vessel_slot].set(jnp.int8(VSTATE_IDLE)),
    )
    out_state = jax.tree_util.tree_map(lambda a, b: jnp.where(ok, a, b), updated, state)
    return out_state, ok


def _maybe_autoclose_lid(
    state: JaxKitchenState,
    vessel_slot: jax.Array | int,
    st_kind: jax.Array | int,
    params: JaxSimParams,
) -> JaxKitchenState:
    cond = (
        state.hide_vessel_contents
        & params.auto_close_lid_on_cook
        & ((st_kind == ST_STOVE) | (st_kind == ST_OVEN))
        & _is_opaque_when_closed(state.vessel_kind[vessel_slot])
    )
    new_lid = jnp.where(cond, jnp.bool_(True), state.vessel_lid_closed[vessel_slot])
    return state.replace(vessel_lid_closed=state.vessel_lid_closed.at[vessel_slot].set(new_lid))


def _plate_matches_recipe(
    items: jax.Array,
    count: jax.Array,
    rec_idx: jax.Array,
    tables: JaxTables,
) -> jax.Array:
    req_len = tables.recipe_req_len[rec_idx]
    strict = tables.recipe_strict[rec_idx]
    req_items = tables.recipe_req_items[rec_idx]
    req_sorted = tables.recipe_req_sorted[rec_idx]

    len_ok = count == req_len
    exact_match = jnp.all(items == req_items)

    idxs = jnp.arange(MAX_PLATE_ITEMS, dtype=jnp.int32)
    masked = jnp.where(idxs < count, items, jnp.int32(SENTINEL_TOKEN))
    sorted_match = jnp.all(jnp.sort(masked) == req_sorted)
    return len_ok & jnp.where(strict, exact_match, sorted_match)


def _plate_can_accept(
    items: jax.Array,
    count: jax.Array,
    new_token: jax.Array,
    rec_idx: jax.Array,
    tables: JaxTables,
) -> jax.Array:
    req_len = tables.recipe_req_len[rec_idx]
    strict = tables.recipe_strict[rec_idx]
    req_items = tables.recipe_req_items[rec_idx]

    has_room = (count < req_len) & (new_token != TOKEN_NONE)
    strict_ok = has_room & (req_items[jnp.minimum(count, MAX_PLATE_ITEMS - 1)] == new_token)

    idxs = jnp.arange(MAX_PLATE_ITEMS, dtype=jnp.int32)
    valid_req = idxs < req_len
    valid_cur = idxs < count
    toks_req = jnp.where(valid_req, req_items, jnp.int32(-1))
    toks_cur = jnp.where(valid_cur, items, jnp.int32(-2))

    new_count_in_req = jnp.sum(toks_req == new_token)
    new_count_in_cur = jnp.sum(toks_cur == new_token)
    cur_ge = (toks_cur[:, None] == toks_cur[None, :]).sum(axis=1)
    req_ge = (toks_cur[:, None] == toks_req[None, :]).sum(axis=1)
    all_cur_ok = jnp.all(jnp.where(valid_cur, cur_ge <= req_ge, True))
    multiset_ok = has_room & all_cur_ok & (new_count_in_cur < new_count_in_req)

    return jnp.where(strict, strict_ok, multiset_ok)


def _add_to_plate(
    state: JaxKitchenState,
    plate_slot: jax.Array | int,
    token: jax.Array,
    tables: JaxTables,
    params: JaxSimParams,
) -> tuple[JaxKitchenState, jax.Array]:
    rec_idx = _current_course_recipe_idx(state)
    items = state.plate_items[plate_slot]
    count = state.plate_count[plate_slot]
    strict_ok = _plate_can_accept(items, count, token, rec_idx, tables)
    loose_ok = (count < MAX_PLATE_ITEMS) & (token != TOKEN_NONE)
    ok = strict_ok if params.strict_plate_filter else loose_ok

    ins_idx = jnp.minimum(count, MAX_PLATE_ITEMS - 1)
    new_items = items.at[ins_idx].set(token)
    new_count = count + jnp.int8(1)
    finished = _plate_matches_recipe(new_items, new_count, rec_idx, tables)
    new_dish = jnp.where(finished, rec_idx, jnp.int32(-1))

    updated = state.replace(
        plate_items=state.plate_items.at[plate_slot].set(new_items),
        plate_count=state.plate_count.at[plate_slot].set(new_count),
        plate_dish_idx=state.plate_dish_idx.at[plate_slot].set(new_dish),
    )
    out_state = jax.tree_util.tree_map(lambda a, b: jnp.where(ok, a, b), updated, state)
    return out_state, ok


def _find_target_station(
    x: jax.Array,
    z: jax.Array,
    yaw: jax.Array,
    tables: JaxTables,
) -> jax.Array:
    fwd_x = -jnp.sin(yaw)
    fwd_z = -jnp.cos(yaw)
    dx = tables.station_pos[:, 0] - x
    dz = tables.station_pos[:, 1] - z
    dist = jnp.hypot(dx, dz)
    inv_d = 1.0 / jnp.maximum(dist, 1e-6)
    dot = fwd_x * (dx * inv_d) + fwd_z * (dz * inv_d)

    valid_facing = (dist <= 1.25) & (dot > 0.40)
    score_facing = jnp.where(valid_facing, dist - 0.90 * dot, jnp.float32(1e9))
    best_facing = jnp.argmin(score_facing)

    valid_near = dist <= 1.05
    score_near = jnp.where(valid_near, dist, jnp.float32(1e9))
    best_near = jnp.argmin(score_near)

    return jnp.where(
        jnp.any(valid_facing),
        best_facing,
        jnp.where(jnp.any(valid_near), best_near, jnp.int32(-1)),
    )


def _handle_interact(
    state: JaxKitchenState,
    sid: jax.Array,
    slot: jax.Array,
    params: JaxSimParams,
    tables: JaxTables,
) -> tuple[JaxKitchenState, jax.Array]:
    kind = tables.station_kind[sid]
    placed_type = state.slot_type[sid]
    held_type = state.slot_type[HELD_SLOT]

    # 1. Storage (fridge, veggies, fruits, pantry): direct pick via INTERACT_0..3
    def branch_storage(st: JaxKitchenState) -> tuple[JaxKitchenState, jax.Array]:
        can_take = (held_type == SLOT_EMPTY) & (tables.station_supply_len[sid] > 0)
        slot_c = jnp.where(slot < tables.station_supply_len[sid], slot, jnp.int32(0))
        ing = tables.station_supply_tokens[sid, jnp.clip(slot_c, 0, 3)]
        taken_st = _set_food_slot(st, HELD_SLOT, ing, PREP_RAW, False)
        out = jax.tree_util.tree_map(lambda a, b: jnp.where(can_take, a, b), taken_st, st)
        return out, jnp.float32(0.0)

    # 2. Cookware Rack: direct pick (0=pan, 1=saucepan, 2=pot) or return empty idle vessel
    def branch_cookware(st: JaxKitchenState) -> tuple[JaxKitchenState, jax.Array]:
        take_cond = held_type == SLOT_EMPTY
        sidx = jnp.minimum(slot, 2)
        rack_s = COOKWARE_SLOT_OFFSET + sidx
        taken_st = jax.tree_util.tree_map(
            lambda a, b: jnp.where(st.slot_type[rack_s] == SLOT_VESSEL, a, b),
            _move_slot(st, rack_s, HELD_SLOT),
            st,
        )

        vkind = st.vessel_kind[HELD_SLOT]
        tidx = COOKWARE_SLOT_OFFSET + jnp.clip(vkind, 0, 2)
        can_return = (
            (held_type == SLOT_VESSEL)
            & (vkind <= VESSEL_POT)
            & (st.slot_type[tidx] == SLOT_EMPTY)
            & (st.vessel_count[HELD_SLOT] == 0)
            & (st.vessel_state[HELD_SLOT] == VSTATE_IDLE)
        )
        ret_st = _move_slot(
            st.replace(vessel_lid_closed=st.vessel_lid_closed.at[HELD_SLOT].set(False)),
            HELD_SLOT,
            tidx,
        )
        put_st = jax.tree_util.tree_map(lambda a, b: jnp.where(can_return, a, b), ret_st, st)
        out = jax.tree_util.tree_map(lambda a, b: jnp.where(take_cond, a, b), taken_st, put_st)
        return out, jnp.float32(0.0)

    # 3. Plates dispenser
    def branch_plates(st: JaxKitchenState) -> tuple[JaxKitchenState, jax.Array]:
        take_st = _set_empty_plate_slot(st, HELD_SLOT)
        put_st = _clear_slot(st, HELD_SLOT)
        out = jax.tree_util.tree_map(
            lambda a, b: jnp.where(held_type == SLOT_EMPTY, a, b),
            take_st,
            jax.tree_util.tree_map(
                lambda a, b: jnp.where((held_type == SLOT_PLATE) & (st.plate_count[HELD_SLOT] == 0), a, b),
                put_st,
                st,
            ),
        )
        return out, jnp.float32(0.0)

    # 4. Trash
    def branch_trash(st: JaxKitchenState) -> tuple[JaxKitchenState, jax.Array]:
        is_fp = (held_type == SLOT_FOOD) | (held_type == SLOT_PLATE)
        fp_st = _clear_slot(st, HELD_SLOT)
        was_used = (
            st.vessel_dirty[HELD_SLOT]
            | (st.vessel_state[HELD_SLOT] == VSTATE_COOKED)
            | (st.vessel_state[HELD_SLOT] == VSTATE_BURNT)
            | (st.vessel_cook_time[HELD_SLOT] > 0.0)
        )
        v_st = _clear_vessel_contents(st, HELD_SLOT, make_dirty=was_used)
        out = jax.tree_util.tree_map(
            lambda a, b: jnp.where(is_fp, a, b),
            fp_st,
            jax.tree_util.tree_map(lambda a, b: jnp.where(held_type == SLOT_VESSEL, a, b), v_st, st),
        )
        return out, jnp.float32(0.0)

    # 5. Serve counter
    def branch_serve(st: JaxKitchenState) -> tuple[JaxKitchenState, jax.Array]:
        is_plate = held_type == SLOT_PLATE
        rec_idx = _current_course_recipe_idx(st)
        matched = is_plate & _plate_matches_recipe(st.plate_items[HELD_SLOT], st.plate_count[HELD_SLOT], rec_idx, tables)

        has_more = (st.course_index + 1) < st.num_courses
        served_st = _clear_slot(st, HELD_SLOT).replace(
            metrics=st.metrics.at[METRIC_DISHES_SERVED].add(1),
            course_index=jnp.where(has_more, st.course_index + 1, st.course_index),
            achieved_milestones=jnp.where(
                has_more,
                jnp.zeros_like(st.achieved_milestones),
                st.achieved_milestones,
            ),
            terminated=jnp.where(has_more, st.terminated, jnp.bool_(True)),
        )
        wrong_st = _clear_slot(st, HELD_SLOT).replace(
            metrics=st.metrics.at[METRIC_WRONG_SERVE].add(1),
        )
        plate_st = jax.tree_util.tree_map(lambda a, b: jnp.where(matched, a, b), served_st, wrong_st)
        out = jax.tree_util.tree_map(lambda a, b: jnp.where(is_plate, a, b), plate_st, st)
        rew = jnp.where(matched, jnp.float32(5.0), jnp.float32(0.0))
        return out, rew

    # 6. Sink
    def branch_sink(st: JaxKitchenState) -> tuple[JaxKitchenState, jax.Array]:
        take_placed = _move_slot(st, sid, HELD_SLOT)
        take_water = _set_food_slot(st, HELD_SLOT, TOKEN_WATER, PREP_RAW, False)
        held_empty_st = jax.tree_util.tree_map(
            lambda a, b: jnp.where(placed_type != SLOT_EMPTY, a, b),
            take_placed,
            take_water,
        )
        can_put = (placed_type == SLOT_EMPTY) & ((held_type == SLOT_VESSEL) | (held_type == SLOT_FOOD))
        put_st = jax.tree_util.tree_map(
            lambda a, b: jnp.where(can_put, a, b),
            _move_slot(st, HELD_SLOT, sid),
            st,
        )
        out = jax.tree_util.tree_map(
            lambda a, b: jnp.where(held_type == SLOT_EMPTY, a, b),
            held_empty_st,
            put_st,
        )
        return out, jnp.float32(0.0)

    # 7. Oven (permanent oven_tray at sid)
    def branch_oven(st: JaxKitchenState) -> tuple[JaxKitchenState, jax.Array]:
        tstate = st.vessel_state[sid]
        tres = st.vessel_result[sid]
        tcount = st.vessel_count[sid]

        take_cooked = _clear_vessel_contents(
            _set_food_slot(st, HELD_SLOT, tres, PREP_COOKED, False),
            sid,
            make_dirty=False,
        )
        take_burnt = _clear_vessel_contents(
            _set_food_slot(st, HELD_SLOT, TOKEN_BURNT_FOOD, PREP_BURNT, False),
            sid,
            make_dirty=False,
        )
        pop_idx = jnp.maximum(tcount - 1, 0)
        pop_tok = st.vessel_contents[sid, pop_idx]
        pop_idle = _set_food_slot(st, HELD_SLOT, pop_tok, PREP_WORKED, False).replace(
            vessel_contents=st.vessel_contents.at[sid, pop_idx].set(0),
            vessel_count=st.vessel_count.at[sid].set(jnp.int8(jnp.maximum(tcount - 1, 0))),
            vessel_result=st.vessel_result.at[sid].set(TOKEN_NONE),
            vessel_target_time=st.vessel_target_time.at[sid].set(0.0),
            vessel_cook_threshold=st.vessel_cook_threshold.at[sid].set(0.0),
            vessel_lid_closed=st.vessel_lid_closed.at[sid].set(False),
        )
        c_cooked = (tstate == VSTATE_COOKED) & (tres != TOKEN_NONE)
        c_burnt = tstate == VSTATE_BURNT
        c_idle = (tstate == VSTATE_IDLE) & (tcount > 0)
        held_none_st = jax.tree_util.tree_map(
            lambda a, b: jnp.where(c_cooked, a, b),
            take_cooked,
            jax.tree_util.tree_map(
                lambda a, b: jnp.where(c_burnt, a, b),
                take_burnt,
                jax.tree_util.tree_map(lambda a, b: jnp.where(c_idle, a, b), pop_idle, st),
            ),
        )

        st_add, add_ok = _try_add_to_vessel(st, sid, st.food_token[HELD_SLOT], tables)
        food_ok_st = _maybe_autoclose_lid(_clear_slot(st_add, HELD_SLOT), sid, ST_OVEN, params)
        held_food_st = jax.tree_util.tree_map(lambda a, b: jnp.where(add_ok, a, b), food_ok_st, st_add)

        st_plate, plate_ok = _add_to_plate(st, HELD_SLOT, tres, tables, params)
        plate_ok_st = _clear_vessel_contents(st_plate, sid, make_dirty=False)
        can_plate = (held_type == SLOT_PLATE) & c_cooked
        held_plate_st = jax.tree_util.tree_map(
            lambda a, b: jnp.where(can_plate & plate_ok, a, b),
            plate_ok_st,
            st,
        )

        out = jax.tree_util.tree_map(
            lambda a, b: jnp.where(held_type == SLOT_EMPTY, a, b),
            held_none_st,
            jax.tree_util.tree_map(
                lambda a, b: jnp.where(held_type == SLOT_FOOD, a, b),
                held_food_st,
                held_plate_st,
            ),
        )
        return out, jnp.float32(0.0)

    # 8. Stove
    def branch_stove(st: JaxKitchenState) -> tuple[JaxKitchenState, jax.Array]:
        can_place_v = (placed_type == SLOT_EMPTY) & (held_type == SLOT_VESSEL) & (st.vessel_kind[HELD_SLOT] <= VESSEL_POT)
        placed_empty_st = jax.tree_util.tree_map(
            lambda a, b: jnp.where(can_place_v, a, b),
            _maybe_autoclose_lid(_move_slot(st, HELD_SLOT, sid), sid, ST_STOVE, params),
            st,
        )

        take_v = _move_slot(
            st.replace(vessel_lid_closed=st.vessel_lid_closed.at[sid].set(False)),
            sid,
            HELD_SLOT,
        )

        st_f, ok_f = _try_add_to_vessel(st, sid, st.food_token[HELD_SLOT], tables)
        st_f_ok = _maybe_autoclose_lid(_clear_slot(st_f, HELD_SLOT), sid, ST_STOVE, params)
        held_f = jax.tree_util.tree_map(lambda a, b: jnp.where(ok_f, a, b), st_f_ok, st_f)

        h_cooked = (held_type == SLOT_VESSEL) & (st.vessel_state[HELD_SLOT] == VSTATE_COOKED) & (st.vessel_result[HELD_SLOT] != TOKEN_NONE)
        st_v, ok_v = _try_add_to_vessel(st, sid, st.vessel_result[HELD_SLOT], tables)
        st_v_ok = _maybe_autoclose_lid(_clear_vessel_contents(st_v, HELD_SLOT, make_dirty=True), sid, ST_STOVE, params)
        held_v = jax.tree_util.tree_map(
            lambda a, b: jnp.where(h_cooked, a, b),
            jax.tree_util.tree_map(lambda a, b: jnp.where(ok_v, a, b), st_v_ok, st_v),
            st,
        )

        p_cooked = (held_type == SLOT_PLATE) & (st.vessel_state[sid] == VSTATE_COOKED) & (st.vessel_result[sid] != TOKEN_NONE)
        st_p, ok_p = _add_to_plate(st, HELD_SLOT, st.vessel_result[sid], tables, params)
        st_p_ok = _clear_vessel_contents(st_p, sid, make_dirty=True)
        held_p = jax.tree_util.tree_map(lambda a, b: jnp.where(p_cooked & ok_p, a, b), st_p_ok, st)

        placed_occ_st = jax.tree_util.tree_map(
            lambda a, b: jnp.where(held_type == SLOT_EMPTY, a, b),
            take_v,
            jax.tree_util.tree_map(
                lambda a, b: jnp.where(held_type == SLOT_FOOD, a, b),
                held_f,
                jax.tree_util.tree_map(
                    lambda a, b: jnp.where(held_type == SLOT_VESSEL, a, b),
                    held_v,
                    held_p,
                ),
            ),
        )
        out = jax.tree_util.tree_map(
            lambda a, b: jnp.where(placed_type == SLOT_EMPTY, a, b),
            placed_empty_st,
            placed_occ_st,
        )
        return out, jnp.float32(0.0)

    # 9. Counter / Chop
    def branch_counter(st: JaxKitchenState) -> tuple[JaxKitchenState, jax.Array]:
        put_st = _move_slot(
            st.replace(
                vessel_lid_closed=jnp.where(
                    held_type == SLOT_VESSEL,
                    st.vessel_lid_closed.at[HELD_SLOT].set(False),
                    st.vessel_lid_closed,
                )
            ),
            HELD_SLOT,
            sid,
        )
        case_empty = jax.tree_util.tree_map(lambda a, b: jnp.where(held_type != SLOT_EMPTY, a, b), put_st, st)

        take_st = _move_slot(
            st.replace(
                vessel_lid_closed=jnp.where(
                    placed_type == SLOT_VESSEL,
                    st.vessel_lid_closed.at[sid].set(False),
                    st.vessel_lid_closed,
                )
            ),
            sid,
            HELD_SLOT,
        )

        # Case C: placed == FOOD
        ptok = st.food_token[sid]
        htok = st.food_token[HELD_SLOT]
        comb_ff = tables.combine_lut[ptok, htok]
        st_ff, rew_ff = _grant_milestone(_clear_slot(_set_food_slot(st, sid, comb_ff, PREP_WORKED, False), HELD_SLOT), comb_ff, tables)
        c_ff_ok = comb_ff != TOKEN_NONE
        pf_hf = jax.tree_util.tree_map(lambda a, b: jnp.where(c_ff_ok, a, b), st_ff, st)
        rew_pf_hf = jnp.where(c_ff_ok, rew_ff, jnp.float32(0.0))

        h_cooked = (st.vessel_state[HELD_SLOT] == VSTATE_COOKED) & (st.vessel_result[HELD_SLOT] != TOKEN_NONE)
        h_res = st.vessel_result[HELD_SLOT]
        comb_fv = tables.combine_lut[ptok, h_res]
        st_fv_comb, rew_fv = _grant_milestone(
            _clear_vessel_contents(_set_food_slot(st, sid, comb_fv, PREP_WORKED, False), HELD_SLOT, make_dirty=True),
            comb_fv,
            tables,
        )
        c_fv_ok = h_cooked & (comb_fv != TOKEN_NONE)
        st_fv_add, add_fv_ok = _try_add_to_vessel(st, HELD_SLOT, ptok, tables)
        st_fv_add_ok = _clear_slot(st_fv_add, sid)
        st_fv_add_res = jax.tree_util.tree_map(lambda a, b: jnp.where(add_fv_ok, a, b), st_fv_add_ok, st_fv_add)
        not_burnt = (~h_cooked) & (st.vessel_state[HELD_SLOT] != VSTATE_BURNT)
        pf_hv = jax.tree_util.tree_map(
            lambda a, b: jnp.where(c_fv_ok, a, b),
            st_fv_comb,
            jax.tree_util.tree_map(lambda a, b: jnp.where(not_burnt, a, b), st_fv_add_res, st),
        )
        rew_pf_hv = jnp.where(c_fv_ok, rew_fv, jnp.float32(0.0))

        st_fp, ok_fp = _add_to_plate(st, HELD_SLOT, ptok, tables, params)
        pf_hp = jax.tree_util.tree_map(
            lambda a, b: jnp.where((st.food_prep[sid] != PREP_BURNT) & ok_fp, a, b),
            _clear_slot(st_fp, sid),
            st,
        )

        case_pf = jax.tree_util.tree_map(
            lambda a, b: jnp.where(held_type == SLOT_FOOD, a, b),
            pf_hf,
            jax.tree_util.tree_map(lambda a, b: jnp.where(held_type == SLOT_VESSEL, a, b), pf_hv, pf_hp),
        )
        rew_pf = jnp.where(held_type == SLOT_FOOD, rew_pf_hf, jnp.where(held_type == SLOT_VESSEL, rew_pf_hv, jnp.float32(0.0)))

        # Case D: placed == VESSEL
        st_vf, ok_vf = _try_add_to_vessel(st, sid, htok, tables)
        pv_hf = jax.tree_util.tree_map(lambda a, b: jnp.where(ok_vf, a, b), _clear_slot(st_vf, HELD_SLOT), st_vf)

        st_vv, ok_vv = _try_add_to_vessel(st, sid, h_res, tables)
        pv_hv_ok = _clear_vessel_contents(st_vv, HELD_SLOT, make_dirty=True)
        pv_hv = jax.tree_util.tree_map(
            lambda a, b: jnp.where(h_cooked, a, b),
            jax.tree_util.tree_map(lambda a, b: jnp.where(ok_vv, a, b), pv_hv_ok, st_vv),
            st,
        )

        p_cooked = (st.vessel_state[sid] == VSTATE_COOKED) & (st.vessel_result[sid] != TOKEN_NONE)
        st_vp, ok_vp = _add_to_plate(st, HELD_SLOT, st.vessel_result[sid], tables, params)
        pv_hp = jax.tree_util.tree_map(
            lambda a, b: jnp.where(p_cooked & ok_vp, a, b),
            _clear_vessel_contents(st_vp, sid, make_dirty=True),
            st,
        )
        case_pv = jax.tree_util.tree_map(
            lambda a, b: jnp.where(held_type == SLOT_FOOD, a, b),
            pv_hf,
            jax.tree_util.tree_map(lambda a, b: jnp.where(held_type == SLOT_VESSEL, a, b), pv_hv, pv_hp),
        )

        # Case E: placed == PLATE
        st_plf, ok_plf = _add_to_plate(st, sid, htok, tables, params)
        ppl_hf = jax.tree_util.tree_map(
            lambda a, b: jnp.where((st.food_prep[HELD_SLOT] != PREP_BURNT) & ok_plf, a, b),
            _clear_slot(st_plf, HELD_SLOT),
            st,
        )
        st_plv, ok_plv = _add_to_plate(st, sid, h_res, tables, params)
        ppl_hv = jax.tree_util.tree_map(
            lambda a, b: jnp.where(h_cooked & ok_plv, a, b),
            _clear_vessel_contents(st_plv, HELD_SLOT, make_dirty=True),
            st,
        )
        case_ppl = jax.tree_util.tree_map(
            lambda a, b: jnp.where(held_type == SLOT_FOOD, a, b),
            ppl_hf,
            jax.tree_util.tree_map(lambda a, b: jnp.where(held_type == SLOT_VESSEL, a, b), ppl_hv, st),
        )

        case_both = jax.tree_util.tree_map(
            lambda a, b: jnp.where(placed_type == SLOT_FOOD, a, b),
            case_pf,
            jax.tree_util.tree_map(
                lambda a, b: jnp.where(placed_type == SLOT_VESSEL, a, b),
                case_pv,
                case_ppl,
            ),
        )
        rew_both = jnp.where(placed_type == SLOT_FOOD, rew_pf, jnp.float32(0.0))

        occ_st = jax.tree_util.tree_map(lambda a, b: jnp.where(held_type == SLOT_EMPTY, a, b), take_st, case_both)
        occ_rew = jnp.where(held_type == SLOT_EMPTY, jnp.float32(0.0), rew_both)
        out = jax.tree_util.tree_map(lambda a, b: jnp.where(placed_type == SLOT_EMPTY, a, b), case_empty, occ_st)
        rew = jnp.where(placed_type == SLOT_EMPTY, jnp.float32(0.0), occ_rew)
        return out, rew

    branches = [
        branch_counter,   # 0: counter
        branch_counter,   # 1: chop
        branch_storage,   # 2: fridge
        branch_storage,   # 3: veggies
        branch_storage,   # 4: fruits
        branch_storage,   # 5: pantry
        branch_cookware,  # 6: cookware
        branch_stove,     # 7: stove
        branch_oven,      # 8: oven
        branch_sink,      # 9: sink
        branch_plates,    # 10: plates
        branch_trash,     # 11: trash
        branch_serve,     # 12: serve
    ]
    return jax.lax.switch(kind, branches, state)


def _handle_work(
    state: JaxKitchenState,
    sid: jax.Array,
    params: JaxSimParams,
    tables: JaxTables,
) -> tuple[JaxKitchenState, jax.Array]:
    kind = tables.station_kind[sid]
    placed_type = state.slot_type[sid]
    held_type = state.slot_type[HELD_SLOT]

    # 1. Decant cooked vessel onto counter/chop
    can_decant = (
        ((kind == ST_COUNTER) | (kind == ST_CHOP))
        & (placed_type == SLOT_EMPTY)
        & (held_type == SLOT_VESSEL)
        & (state.vessel_state[HELD_SLOT] == VSTATE_COOKED)
        & (state.vessel_result[HELD_SLOT] != TOKEN_NONE)
    )
    decant_st = _clear_vessel_contents(
        _set_food_slot(state, sid, state.vessel_result[HELD_SLOT], PREP_COOKED, False),
        HELD_SLOT,
        make_dirty=True,
    )

    # 2. Chop / Work transform on chopping board
    is_chop_food = (kind == ST_CHOP) & (placed_type == SLOT_FOOD)
    ptok = state.food_token[sid]
    base_id = tables.base_kind_lut[ptok]
    can_raw_chop = (
        is_chop_food
        & (state.food_prep[sid] == PREP_RAW)
        & tables.can_chop_lut[base_id]
        & (~(tables.needs_wash_lut[base_id] & (~state.food_washed[sid])))
    )
    chop_prog = state.food_work_prog[sid] + params.work_step_progress
    chop_done = chop_prog >= (1.0 - 1e-6)
    chopped_tok = tables.chopped_token_lut[ptok]
    st_chop_prog = state.replace(food_work_prog=state.food_work_prog.at[sid].set(chop_prog))
    st_chop_done_raw = state.replace(
        food_prep=state.food_prep.at[sid].set(jnp.int8(PREP_CHOPPED)),
        food_token=state.food_token.at[sid].set(chopped_tok),
        food_work_prog=state.food_work_prog.at[sid].set(jnp.float32(0.0)),
        metrics=state.metrics.at[METRIC_CHOPS].add(1),
    )
    st_chop_done, rew_chop = _grant_milestone(st_chop_done_raw, chopped_tok, tables)
    st_chop_branch = jax.tree_util.tree_map(lambda a, b: jnp.where(chop_done, a, b), st_chop_done, st_chop_prog)
    rew_chop_branch = jnp.where(chop_done, rew_chop, jnp.float32(0.0))

    wt_tok = tables.work_transform_lut[ptok]
    can_work_tf = is_chop_food & (~can_raw_chop) & (wt_tok != TOKEN_NONE)
    st_wt_prog = st_chop_prog
    st_wt_done_raw = state.replace(
        food_token=state.food_token.at[sid].set(wt_tok),
        food_prep=state.food_prep.at[sid].set(jnp.int8(PREP_WORKED)),
        food_work_prog=state.food_work_prog.at[sid].set(jnp.float32(0.0)),
        metrics=state.metrics.at[METRIC_CHOPS].add(1),
    )
    st_wt_done, rew_wt = _grant_milestone(st_wt_done_raw, wt_tok, tables)
    st_wt_branch = jax.tree_util.tree_map(lambda a, b: jnp.where(chop_done, a, b), st_wt_done, st_wt_prog)
    rew_wt_branch = jnp.where(chop_done, rew_wt, jnp.float32(0.0))

    # 3. Sink: wash dirty vessel or unwashed food (placed if not None else held)
    is_sink = kind == ST_SINK
    t_slot = jnp.where(placed_type != SLOT_EMPTY, sid, jnp.int32(HELD_SLOT))
    t_type = state.slot_type[t_slot]

    can_wash_v = is_sink & (t_type == SLOT_VESSEL) & state.vessel_dirty[t_slot]
    vw_prog = state.vessel_wash_prog[t_slot] + params.work_step_progress
    vw_done = vw_prog >= (1.0 - 1e-6)
    st_vw_prog = state.replace(vessel_wash_prog=state.vessel_wash_prog.at[t_slot].set(vw_prog))
    st_vw_done = state.replace(
        vessel_dirty=state.vessel_dirty.at[t_slot].set(False),
        vessel_wash_prog=state.vessel_wash_prog.at[t_slot].set(jnp.float32(0.0)),
        metrics=state.metrics.at[METRIC_WASHES].add(1),
    )
    st_vw_branch = jax.tree_util.tree_map(lambda a, b: jnp.where(vw_done, a, b), st_vw_done, st_vw_prog)

    ftok_t = state.food_token[t_slot]
    fbase_t = tables.base_kind_lut[ftok_t]
    can_wash_f = is_sink & (t_type == SLOT_FOOD) & tables.needs_wash_lut[fbase_t] & (~state.food_washed[t_slot])
    fw_prog = state.food_work_prog[t_slot] + params.work_step_progress
    fw_done = fw_prog >= (1.0 - 1e-6)
    washed_tok = jnp.where(
        state.food_prep[t_slot] == PREP_RAW,
        tables.washed_token_lut[ftok_t],
        ftok_t,
    )
    st_fw_prog = state.replace(food_work_prog=state.food_work_prog.at[t_slot].set(fw_prog))
    st_fw_done_raw = state.replace(
        food_washed=state.food_washed.at[t_slot].set(True),
        food_token=state.food_token.at[t_slot].set(washed_tok),
        food_work_prog=state.food_work_prog.at[t_slot].set(jnp.float32(0.0)),
        metrics=state.metrics.at[METRIC_WASHES].add(1),
    )
    st_fw_done, rew_fw = _grant_milestone(st_fw_done_raw, washed_tok, tables)
    st_fw_branch = jax.tree_util.tree_map(lambda a, b: jnp.where(fw_done, a, b), st_fw_done, st_fw_prog)
    rew_fw_branch = jnp.where(fw_done, rew_fw, jnp.float32(0.0))

    out_state = jax.tree_util.tree_map(
        lambda a, b: jnp.where(can_decant, a, b),
        decant_st,
        jax.tree_util.tree_map(
            lambda a, b: jnp.where(can_raw_chop, a, b),
            st_chop_branch,
            jax.tree_util.tree_map(
                lambda a, b: jnp.where(can_work_tf, a, b),
                st_wt_branch,
                jax.tree_util.tree_map(
                    lambda a, b: jnp.where(can_wash_v, a, b),
                    st_vw_branch,
                    jax.tree_util.tree_map(lambda a, b: jnp.where(can_wash_f, a, b), st_fw_branch, state),
                ),
            ),
        ),
    )
    out_rew = jnp.where(
        can_raw_chop,
        rew_chop_branch,
        jnp.where(can_work_tf, rew_wt_branch, jnp.where(can_wash_f, rew_fw_branch, jnp.float32(0.0))),
    )
    return out_state, out_rew


def _handle_toggle_lid(state: JaxKitchenState, sid: jax.Array) -> JaxKitchenState:
    can_toggle = (state.slot_type[sid] == SLOT_VESSEL) & _is_opaque_when_closed(state.vessel_kind[sid])
    new_lid = jnp.where(can_toggle, ~state.vessel_lid_closed[sid], state.vessel_lid_closed[sid])
    return state.replace(vessel_lid_closed=state.vessel_lid_closed.at[sid].set(new_lid))


def _advance_cooking(
    state: JaxKitchenState,
    params: JaxSimParams,
    tables: JaxTables,
) -> tuple[JaxKitchenState, jax.Array]:
    dt = jnp.float32(params.dt)
    if isinstance(params.dt, float) and isinstance(params.burn_grace_sec, float):
        burn_grace = jnp.float32(compute_float32_step_threshold(params.burn_grace_sec, params.dt))
    else:
        burn_grace = jnp.float32(params.burn_grace_sec)
    total_rew = jnp.float32(0.0)

    for sid in COOK_STATION_INDICES:
        active = (
            (state.slot_type[sid] == SLOT_VESSEL)
            & (~state.vessel_dirty[sid])
            & (state.vessel_target_time[sid] > 0.0)
            & (state.vessel_state[sid] != VSTATE_BURNT)
        )

        cur_vstate = state.vessel_state[sid]
        entered_cooking = jnp.where(cur_vstate == VSTATE_IDLE, jnp.int8(VSTATE_COOKING), cur_vstate)

        is_cooking = active & (entered_cooking == VSTATE_COOKING)
        new_cook_time = state.vessel_cook_time[sid] + dt
        just_cooked = is_cooking & (new_cook_time >= state.vessel_cook_threshold[sid])

        was_cooked = active & (entered_cooking == VSTATE_COOKED)
        new_overcook = state.vessel_overcook[sid] + dt
        just_burnt = was_cooked & (new_overcook >= burn_grace)

        final_vstate = jnp.where(
            just_cooked,
            jnp.int8(VSTATE_COOKED),
            jnp.where(just_burnt, jnp.int8(VSTATE_BURNT), entered_cooking),
        )
        final_cook_time = jnp.where(is_cooking, new_cook_time, state.vessel_cook_time[sid])
        final_overcook = jnp.where(
            just_cooked,
            jnp.float32(0.0),
            jnp.where(was_cooked, new_overcook, state.vessel_overcook[sid]),
        )
        final_res = jnp.where(just_burnt, jnp.int32(TOKEN_BURNT_FOOD), state.vessel_result[sid])
        final_metrics = jnp.where(just_burnt, state.metrics.at[METRIC_BURN].add(1), state.metrics)

        updated = state.replace(
            vessel_state=state.vessel_state.at[sid].set(final_vstate),
            vessel_cook_time=state.vessel_cook_time.at[sid].set(final_cook_time),
            vessel_overcook=state.vessel_overcook.at[sid].set(final_overcook),
            vessel_result=state.vessel_result.at[sid].set(final_res),
            metrics=final_metrics,
        )
        state = jax.tree_util.tree_map(lambda a, b: jnp.where(active, a, b), updated, state)

        res_tok = state.vessel_result[sid]
        m_state, m_rew = _grant_milestone(state, res_tok, tables)
        grant_cond = just_cooked & (res_tok != TOKEN_NONE)
        state = jax.tree_util.tree_map(lambda a, b: jnp.where(grant_cond, a, b), m_state, state)
        total_rew = total_rew + jnp.where(grant_cond, m_rew, jnp.float32(0.0))

    return state, total_rew


def reset_sim(
    dish_idx: int | jax.Array = 11,
    params: JaxSimParams = JaxSimParams(),
    rng_state: jax.Array | int | None = None,
    hide_vessel_contents: bool | jax.Array | None = None,
) -> JaxKitchenState:
    """Reset Pure-JAX kitchen simulation to initial state."""
    tables = get_jax_tables()
    d_idx = jnp.asarray(dish_idx, dtype=jnp.int32)
    courses = tables.course_lists[d_idx]
    num_courses = tables.course_counts[d_idx]
    eff_max = jnp.where(
        jnp.int32(params.max_steps) > 0,
        jnp.int32(params.max_steps),
        tables.recipe_max_steps[d_idx],
    )
    eff_hide = (
        jnp.bool_(params.hide_vessel_contents)
        if hide_vessel_contents is None
        else jnp.bool_(hide_vessel_contents)
    )

    r_state = jnp.uint32(seed_to_u32(params.seed)) if rng_state is None else jnp.uint32(rng_state)

    r_spawn, ux = jax_splitmix32_uniform(r_state)
    r_spawn, uz = jax_splitmix32_uniform(r_spawn)
    r_spawn, yaw_idx = jax_splitmix32_randint(r_spawn, 0, 8)
    rx = jnp.float32(-1.35) + ux * jnp.float32(2.70)
    rz = jnp.float32(-0.90) + uz * jnp.float32(1.80)
    ryaw = yaw_idx.astype(jnp.float32) * jnp.float32(math.pi / 4.0)
    chef_x = jnp.where(params.randomize_spawn, rx, jnp.float32(-0.2))
    chef_z = jnp.where(params.randomize_spawn, rz, jnp.float32(-0.1))
    chef_yaw = jnp.where(params.randomize_spawn, ryaw, jnp.float32(math.pi))
    r_state = jnp.where(params.randomize_spawn, r_spawn, r_state)

    slot_type = jnp.zeros((NUM_SLOTS,), dtype=jnp.int8)
    vessel_kind = jnp.zeros((NUM_SLOTS,), dtype=jnp.int8)
    vessel_dirty = jnp.zeros((NUM_SLOTS,), dtype=bool)

    # Built-in oven tray at oven_3_4
    slot_type = slot_type.at[OVEN_IDX].set(jnp.int8(SLOT_VESSEL))
    vessel_kind = vessel_kind.at[OVEN_IDX].set(jnp.int8(VESSEL_OVEN_TRAY))

    # Cookware rack slots: 19=pan, 20=saucepan, 21=pot
    for idx, vk in enumerate((VESSEL_PAN, VESSEL_SAUCEPAN, VESSEL_POT)):
        slot_type = slot_type.at[COOKWARE_SLOT_OFFSET + idx].set(jnp.int8(SLOT_VESSEL))
        vessel_kind = vessel_kind.at[COOKWARE_SLOT_OFFSET + idx].set(jnp.int8(vk))

    # Optional shift handover
    handover_sids = jnp.array(HANDOVER_STATION_INDICES, dtype=jnp.int32)
    r_ho = r_state
    ho_slot_type = slot_type
    ho_vessel_kind = vessel_kind
    ho_vessel_dirty = vessel_dirty
    placed_locs = jnp.full((3,), -1, dtype=jnp.int32)

    for v_idx in range(3):
        r_ho, u_place = jax_splitmix32_uniform(r_ho)
        r_ho, st_pick = jax_splitmix32_randint(r_ho, 0, len(HANDOVER_STATION_INDICES))
        target_sid = handover_sids[st_pick]
        rack_s = COOKWARE_SLOT_OFFSET + v_idx
        can_move = (u_place >= 0.4) & (ho_slot_type[target_sid] == SLOT_EMPTY)
        ho_slot_type = jnp.where(
            can_move,
            ho_slot_type.at[target_sid].set(ho_slot_type[rack_s]).at[rack_s].set(jnp.int8(SLOT_EMPTY)),
            ho_slot_type,
        )
        ho_vessel_kind = jnp.where(
            can_move,
            ho_vessel_kind.at[target_sid].set(ho_vessel_kind[rack_s]).at[rack_s].set(jnp.int8(0)),
            ho_vessel_kind,
        )
        placed_locs = placed_locs.at[v_idx].set(jnp.where(can_move, target_sid, jnp.int32(-1)))

    r_ho, u_dirty = jax_splitmix32_uniform(r_ho)
    r_ho, dirty_idx = jax_splitmix32_randint(r_ho, 0, 3)
    d_loc = placed_locs[dirty_idx]
    do_dirty = (u_dirty < 0.35) & (d_loc >= 0)
    ho_vessel_dirty = ho_vessel_dirty.at[jnp.maximum(d_loc, 0)].set(
        jnp.where(do_dirty, True, ho_vessel_dirty[jnp.maximum(d_loc, 0)])
    )

    slot_type = jnp.where(params.shift_handover, ho_slot_type, slot_type)
    vessel_kind = jnp.where(params.shift_handover, ho_vessel_kind, vessel_kind)
    vessel_dirty = jnp.where(params.shift_handover, ho_vessel_dirty, vessel_dirty)
    r_state = jnp.where(params.shift_handover, r_ho, r_state)

    return JaxKitchenState(
        rng_state=r_state,
        step_count=jnp.int32(0),
        max_steps=eff_max,
        dish_idx=d_idx,
        courses=courses,
        num_courses=num_courses,
        course_index=jnp.int32(0),
        hide_vessel_contents=eff_hide,
        chef_x=chef_x,
        chef_z=chef_z,
        chef_yaw=chef_yaw,
        slot_type=slot_type,
        food_token=jnp.zeros((NUM_SLOTS,), dtype=jnp.int32),
        food_prep=jnp.zeros((NUM_SLOTS,), dtype=jnp.int8),
        food_washed=jnp.zeros((NUM_SLOTS,), dtype=bool),
        food_work_prog=jnp.zeros((NUM_SLOTS,), dtype=jnp.float32),
        vessel_kind=vessel_kind,
        vessel_contents=jnp.zeros((NUM_SLOTS, MAX_VESSEL_CONTENTS), dtype=jnp.int32),
        vessel_count=jnp.zeros((NUM_SLOTS,), dtype=jnp.int8),
        vessel_result=jnp.zeros((NUM_SLOTS,), dtype=jnp.int32),
        vessel_cook_time=jnp.zeros((NUM_SLOTS,), dtype=jnp.float32),
        vessel_target_time=jnp.zeros((NUM_SLOTS,), dtype=jnp.float32),
        vessel_cook_threshold=jnp.zeros((NUM_SLOTS,), dtype=jnp.float32),
        vessel_overcook=jnp.zeros((NUM_SLOTS,), dtype=jnp.float32),
        vessel_state=jnp.zeros((NUM_SLOTS,), dtype=jnp.int8),
        vessel_dirty=vessel_dirty,
        vessel_wash_prog=jnp.zeros((NUM_SLOTS,), dtype=jnp.float32),
        vessel_lid_closed=jnp.zeros((NUM_SLOTS,), dtype=bool),
        plate_items=jnp.zeros((NUM_SLOTS, MAX_PLATE_ITEMS), dtype=jnp.int32),
        plate_count=jnp.zeros((NUM_SLOTS,), dtype=jnp.int8),
        plate_dish_idx=jnp.full((NUM_SLOTS,), -1, dtype=jnp.int32),
        achieved_milestones=jnp.zeros((MAX_MILESTONES,), dtype=bool),
        terminated=jnp.bool_(False),
        truncated=jnp.bool_(False),
        metrics=jnp.zeros((NUM_METRICS,), dtype=jnp.int32),
    )


def step_sim(
    state: JaxKitchenState,
    action: jax.Array | int,
    params: JaxSimParams = JaxSimParams(),
) -> tuple[JaxKitchenState, jax.Array, jax.Array, jax.Array]:
    """Advance Pure-JAX simulation by one 15 Hz step (Discrete(15) action space)."""
    tables = get_jax_tables()
    act = jnp.asarray(action, dtype=jnp.int32)
    dt = jnp.float32(params.dt)

    already_done = state.terminated | state.truncated

    def _active_step(st: JaxKitchenState) -> tuple[JaxKitchenState, jax.Array, jax.Array, jax.Array]:
        # 1. 8-directional movement (Action 1..8)
        is_move = (act >= 1) & (act <= 8)
        mvec = tables.move_vectors[jnp.clip(act, 0, 8)]
        move_yaw = jnp.atan2(-mvec[0], -mvec[1])
        move_x, move_z = _clamp_pos(
            st.chef_x + mvec[0] * jnp.float32(params.move_speed) * dt,
            st.chef_z + mvec[1] * jnp.float32(params.move_speed) * dt,
        )

        moved_st = st.replace(
            chef_x=jnp.where(is_move, move_x, st.chef_x),
            chef_z=jnp.where(is_move, move_z, st.chef_z),
            chef_yaw=jnp.where(is_move, move_yaw, st.chef_yaw),
        )

        # 2. Station Interactions (9..12=INTERACT_0..3, 13=WORK, 14=TOGGLE_LID)
        target_sid = _find_target_station(moved_st.chef_x, moved_st.chef_z, moved_st.chef_yaw, tables)
        has_target = target_sid >= 0
        safe_sid = jnp.maximum(target_sid, 0)

        is_interact = has_target & (act >= 9) & (act <= 12)
        is_work = has_target & (act == 13)
        is_lid = has_target & (act == 14)

        st_i, rew_i = _handle_interact(moved_st, safe_sid, act - 9, params, tables)
        st_w, rew_w = _handle_work(moved_st, safe_sid, params, tables)
        st_l = _handle_toggle_lid(moved_st, safe_sid)

        post_act_st = jax.tree_util.tree_map(
            lambda a, b: jnp.where(is_interact, a, b),
            st_i,
            jax.tree_util.tree_map(
                lambda a, b: jnp.where(is_work, a, b),
                st_w,
                jax.tree_util.tree_map(lambda a, b: jnp.where(is_lid, a, b), st_l, moved_st),
            ),
        )
        act_rew = jnp.where(is_interact, rew_i, jnp.where(is_work, rew_w, jnp.float32(0.0)))

        # 3. Advance Stoves & Oven Cooking Timers
        cooked_st, cook_rew = _advance_cooking(post_act_st, params, tables)
        total_rew = act_rew + cook_rew

        new_step = cooked_st.step_count + 1
        new_trunc = (~cooked_st.terminated) & (new_step >= cooked_st.max_steps)
        final_st = cooked_st.replace(step_count=new_step, truncated=new_trunc)
        return final_st, total_rew, final_st.terminated, final_st.truncated

    return jax.lax.cond(
        already_done,
        lambda s: (s, jnp.float32(0.0), s.terminated, s.truncated),
        _active_step,
        state,
    )
