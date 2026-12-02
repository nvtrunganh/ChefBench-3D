"""Tests for Pure-JAX kitchen simulation mechanics, recipes, and POMDP mode."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from chefbench.config import Action
from chefbench.layout import STATION_BY_ID, approach_point_for_station
from chefbench.recipes import (
    BASE_INGREDIENTS,
    COOK_RULES,
    COUNTER_COMBINE_RULES,
    RECIPES,
    TASTING_MENU_COURSES,
    WORK_TRANSFORM_RULES,
)
from chefbench.jax_backend import JaxKitchenState, JaxSimParams, reset_sim, step_sim
from chefbench.jax_backend.tokens import (
    ALL_DISH_IDS,
    DISH_TO_IDX,
    HELD_SLOT,
    ID_TO_TOKEN,
    METRIC_BURN,
    METRIC_CHOPS,
    METRIC_DIRTY_BLOCK,
    METRIC_DISHES_SERVED,
    METRIC_MILESTONES,
    METRIC_WASHES,
    METRIC_WRONG_SERVE,
    PREP_BURNT,
    PREP_CHOPPED,
    PREP_COOKED,
    PREP_RAW,
    PREP_WORKED,
    SLOT_EMPTY,
    SLOT_FOOD,
    SLOT_PLATE,
    SLOT_VESSEL,
    STATION_ID_TO_IDX,
    TOKEN_TO_ID,
    VSTATE_BURNT,
    VSTATE_COOKED,
)


def _dir_to_move_action(dx: float, dz: float) -> int:
    angle = math.atan2(dz, dx)
    octant = int(round(angle / (math.pi / 4.0))) % 8
    mapping = {
        0: Action.MOVE_E,
        1: Action.MOVE_SE,
        2: Action.MOVE_S,
        3: Action.MOVE_SW,
        4: Action.MOVE_W,
        5: Action.MOVE_NW,
        6: Action.MOVE_N,
        7: Action.MOVE_NE,
    }
    return int(mapping[octant])


def _walk_to_station(
    state: JaxKitchenState,
    station_id: str,
    step_fn,
) -> JaxKitchenState:
    ax, az, ayaw = approach_point_for_station(STATION_BY_ID[station_id])
    for _ in range(40):
        dx = ax - float(state.chef_x)
        dz = az - float(state.chef_z)
        if math.hypot(dx, dz) <= 0.18:
            break
        act = _dir_to_move_action(dx, dz)
        state, _, _, _ = step_fn(state, jnp.int32(act))
    # Ensure chef faces the station
    fx, fz = -math.sin(ayaw), -math.cos(ayaw)
    face_act = _dir_to_move_action(fx, fz)
    state, _, _, _ = step_fn(state, jnp.int32(face_act))
    return state


def _interact_station(
    state: JaxKitchenState,
    station_id: str,
    slot: int,
    step_fn,
) -> tuple[JaxKitchenState, float]:
    state = _walk_to_station(state, station_id, step_fn)
    state, rew, _, _ = step_fn(state, jnp.int32(int(Action.INTERACT_0) + slot))
    return state, float(rew)


def _work_station(
    state: JaxKitchenState,
    station_id: str,
    ticks: int,
    step_fn,
) -> tuple[JaxKitchenState, float]:
    state = _walk_to_station(state, station_id, step_fn)
    total_rew = 0.0
    for _ in range(ticks):
        state, rew, _, _ = step_fn(state, jnp.int32(Action.WORK))
        total_rew += float(rew)
    return state, total_rew


def test_all_recipes_and_tokens_consistent() -> None:
    assert len(RECIPES) == 13
    assert len(TASTING_MENU_COURSES) == 3
    for c in TASTING_MENU_COURSES:
        assert c in RECIPES

    known_tokens = set(ID_TO_TOKEN)
    for k, spec in BASE_INGREDIENTS.items():
        assert k in known_tokens
        if spec.needs_wash:
            assert f"washed_{k}" in known_tokens
        if spec.can_chop:
            assert f"chopped_{k}" in known_tokens

    for (a, b), res in COUNTER_COMBINE_RULES.items():
        assert a in known_tokens and b in known_tokens and res in known_tokens
    for src, dst in WORK_TRANSFORM_RULES.items():
        assert src in known_tokens and dst in known_tokens
    for (_, ings), (res, dur) in COOK_RULES.items():
        assert dur > 0.0 and res in known_tokens
        for ing in ings:
            assert ing in known_tokens

    for rec in RECIPES.values():
        for tok in rec.required_plate_items:
            assert tok in known_tokens
        for m in rec.milestone_items:
            assert m in known_tokens


def test_end_to_end_simple_tomato_soup_and_direct_pick() -> None:
    params = JaxSimParams(randomize_spawn=False, hide_vessel_contents=False)
    step_fn = jax.jit(lambda s, a: step_sim(s, a, params))
    st = reset_sim(DISH_TO_IDX["simple_tomato_soup"], params)
    total_rew = 0.0

    # 1. Direct-pick Pot (slot 2) from cookware_0_1 and place on stove_1_4
    st, _ = _interact_station(st, "cookware_0_1", 2, step_fn)
    assert int(st.slot_type[HELD_SLOT]) == SLOT_VESSEL
    st, _ = _interact_station(st, "stove_1_4", 0, step_fn)
    assert int(st.slot_type[HELD_SLOT]) == SLOT_EMPTY

    # 2. Grab tomato (slot 0), chop -> chopped_tomato, add to pot
    st, _ = _interact_station(st, "veggies_2_0", 0, step_fn)
    assert ID_TO_TOKEN[int(st.food_token[HELD_SLOT])] == "tomato"
    st, _ = _interact_station(st, "chop_0_3", 0, step_fn)
    st, r = _work_station(st, "chop_0_3", 4, step_fn)
    total_rew += r
    assert r == 0.5  # chopped_tomato milestone
    st, _ = _interact_station(st, "chop_0_3", 0, step_fn)
    assert int(st.food_prep[HELD_SLOT]) == PREP_CHOPPED
    st, _ = _interact_station(st, "stove_1_4", 0, step_fn)

    # 3. Grab onion (slot 1), chop -> chopped_onion, add to pot
    st, _ = _interact_station(st, "veggies_2_0", 1, step_fn)
    assert ID_TO_TOKEN[int(st.food_token[HELD_SLOT])] == "onion"
    st, _ = _interact_station(st, "chop_0_3", 0, step_fn)
    st, r = _work_station(st, "chop_0_3", 4, step_fn)
    total_rew += r
    assert r == 0.5  # chopped_onion milestone
    st, _ = _interact_station(st, "chop_0_3", 0, step_fn)
    st, _ = _interact_station(st, "stove_1_4", 0, step_fn)

    # 4. Grab water from sink and add to pot -> starts cooking
    st, _ = _interact_station(st, "sink_0_2", 0, step_fn)
    assert ID_TO_TOKEN[int(st.food_token[HELD_SLOT])] == "water"
    st, _ = _interact_station(st, "stove_1_4", 0, step_fn)

    # Wait 4.5s (68 steps at 15 Hz) until cooked
    for _ in range(70):
        st, r, _, _ = step_fn(st, jnp.int32(Action.IDLE))
        total_rew += float(r)
        if int(st.vessel_state[STATION_ID_TO_IDX["stove_1_4"]]) == VSTATE_COOKED:
            break
    assert int(st.vessel_state[STATION_ID_TO_IDX["stove_1_4"]]) == VSTATE_COOKED

    # 5. Grab plate, ladle soup, serve
    st, _ = _interact_station(st, "plates_5_1", 0, step_fn)
    st, _ = _interact_station(st, "stove_1_4", 0, step_fn)
    assert int(st.slot_type[HELD_SLOT]) == SLOT_PLATE
    assert int(st.plate_dish_idx[HELD_SLOT]) == DISH_TO_IDX["simple_tomato_soup"]
    assert bool(st.vessel_dirty[STATION_ID_TO_IDX["stove_1_4"]]) is True

    st, r = _interact_station(st, "serve_5_2", 0, step_fn)
    total_rew += r
    assert bool(st.terminated) is True
    assert int(st.metrics[METRIC_DISHES_SERVED]) == 1
    assert int(st.metrics[METRIC_MILESTONES]) == 3
    assert abs(total_rew - 6.5) < 1e-5


def test_wash_before_chop_burn_dirty_block_trash_and_decant() -> None:
    params = JaxSimParams(randomize_spawn=False)
    step_fn = jax.jit(lambda s, a: step_sim(s, a, params))
    st = reset_sim(DISH_TO_IDX["citrus_cream_fish"], params)

    # Grab fish (slot 1 from fridge_1_0), place on chop_0_3 -> chop must be blocked until washed
    st, _ = _interact_station(st, "fridge_1_0", 1, step_fn)
    assert ID_TO_TOKEN[int(st.food_token[HELD_SLOT])] == "fish"
    st, _ = _interact_station(st, "chop_0_3", 0, step_fn)
    st, _ = _work_station(st, "chop_0_3", 4, step_fn)
    assert int(st.food_prep[STATION_ID_TO_IDX["chop_0_3"]]) == PREP_RAW

    # Pick fish, wash at sink_0_2, then chop at chop_0_3
    st, _ = _interact_station(st, "chop_0_3", 0, step_fn)
    st, _ = _interact_station(st, "sink_0_2", 0, step_fn)
    st, _ = _work_station(st, "sink_0_2", 4, step_fn)
    assert bool(st.food_washed[STATION_ID_TO_IDX["sink_0_2"]]) is True
    assert ID_TO_TOKEN[int(st.food_token[STATION_ID_TO_IDX["sink_0_2"]])] == "washed_fish"
    assert int(st.metrics[METRIC_WASHES]) == 1

    st, _ = _interact_station(st, "sink_0_2", 0, step_fn)
    st, _ = _interact_station(st, "chop_0_3", 0, step_fn)
    st, _ = _work_station(st, "chop_0_3", 4, step_fn)
    assert int(st.food_prep[STATION_ID_TO_IDX["chop_0_3"]]) == PREP_CHOPPED
    assert int(st.metrics[METRIC_CHOPS]) == 1

    # Grab pan (slot 0), sear chopped_fish, let it burn (> 3.5s + 2.8s)
    st, _ = _interact_station(st, "chop_0_3", 0, step_fn)
    st, _ = _interact_station(st, "counter_4_4", 0, step_fn)  # stage chopped_fish on counter_4_4
    st, _ = _interact_station(st, "cookware_0_1", 0, step_fn)
    st, _ = _interact_station(st, "stove_1_4", 0, step_fn)
    st, _ = _interact_station(st, "counter_4_4", 0, step_fn)
    st, _ = _interact_station(st, "stove_1_4", 0, step_fn)  # add chopped_fish to pan

    for _ in range(110):
        st, _, _, _ = step_fn(st, jnp.int32(Action.IDLE))
    assert int(st.vessel_state[STATION_ID_TO_IDX["stove_1_4"]]) == VSTATE_BURNT
    assert int(st.metrics[METRIC_BURN]) == 1

    # Pick burnt pan, dump at trash_5_3 -> pan becomes dirty
    st, _ = _interact_station(st, "stove_1_4", 0, step_fn)
    st, _ = _interact_station(st, "trash_5_3", 0, step_fn)
    assert bool(st.vessel_dirty[HELD_SLOT]) is True

    # Try adding meat to dirty pan -> blocked and increments METRIC_DIRTY_BLOCK
    st, _ = _interact_station(st, "stove_1_4", 0, step_fn)
    st, _ = _interact_station(st, "fridge_1_0", 0, step_fn)
    st, _ = _interact_station(st, "stove_1_4", 0, step_fn)
    assert int(st.metrics[METRIC_DIRTY_BLOCK]) == 1

    # Dump meat, wash pan at sink, sear meat, decant onto counter_4_4 with WORK
    st, _ = _interact_station(st, "trash_5_3", 0, step_fn)
    st, _ = _interact_station(st, "stove_1_4", 0, step_fn)
    st, _ = _interact_station(st, "sink_0_2", 0, step_fn)
    st, _ = _work_station(st, "sink_0_2", 4, step_fn)
    assert bool(st.vessel_dirty[STATION_ID_TO_IDX["sink_0_2"]]) is False
    st, _ = _interact_station(st, "sink_0_2", 0, step_fn)
    st, _ = _interact_station(st, "stove_1_4", 0, step_fn)
    st, _ = _interact_station(st, "fridge_1_0", 0, step_fn)
    st, _ = _interact_station(st, "stove_1_4", 0, step_fn)
    for _ in range(70):
        st, _, _, _ = step_fn(st, jnp.int32(Action.IDLE))
    assert int(st.vessel_state[STATION_ID_TO_IDX["stove_1_4"]]) == VSTATE_COOKED
    st, _ = _interact_station(st, "stove_1_4", 0, step_fn)
    st, _ = _work_station(st, "counter_4_4", 1, step_fn)
    assert int(st.slot_type[STATION_ID_TO_IDX["counter_4_4"]]) == SLOT_FOOD
    assert ID_TO_TOKEN[int(st.food_token[STATION_ID_TO_IDX["counter_4_4"]])] == "seared_meat"
    assert int(st.food_prep[STATION_ID_TO_IDX["counter_4_4"]]) == PREP_COOKED
    assert bool(st.vessel_dirty[HELD_SLOT]) is True


def test_combine_oven_pomdp_lid_and_plate_filters() -> None:
    params_pomdp = JaxSimParams(randomize_spawn=False, hide_vessel_contents=True, strict_plate_filter=True)
    step_p = jax.jit(lambda s, a: step_sim(s, a, params_pomdp))
    st = reset_sim(DISH_TO_IDX["seafood_bouillabaisse"], params_pomdp)

    # Combine flour (pantry slot 0) + water -> dough on counter_4_4
    st, _ = _interact_station(st, "pantry_4_0", 0, step_p)
    st, _ = _interact_station(st, "counter_4_4", 0, step_p)
    st, _ = _interact_station(st, "sink_0_2", 0, step_p)
    st, _ = _interact_station(st, "counter_4_4", 0, step_p)
    assert ID_TO_TOKEN[int(st.food_token[STATION_ID_TO_IDX["counter_4_4"]])] == "dough"
    assert int(st.food_prep[STATION_ID_TO_IDX["counter_4_4"]]) == PREP_WORKED

    # Put dough into oven -> auto closes lid in POMDP mode, TOGGLE_LID opens it
    st, _ = _interact_station(st, "counter_4_4", 0, step_p)
    st, _ = _interact_station(st, "oven_3_4", 0, step_p)
    oven_idx = STATION_ID_TO_IDX["oven_3_4"]
    assert bool(st.vessel_lid_closed[oven_idx]) is True
    st = _walk_to_station(st, "oven_3_4", step_p)
    st, _, _, _ = step_p(st, jnp.int32(Action.TOGGLE_LID))
    assert bool(st.vessel_lid_closed[oven_idx]) is False
    st, _, _, _ = step_p(st, jnp.int32(Action.TOGGLE_LID))
    assert bool(st.vessel_lid_closed[oven_idx]) is True

    # Strict plate filter rejects wrong ingredient (e.g. tomato) on seafood_bouillabaisse
    st, _ = _interact_station(st, "plates_5_1", 0, step_p)
    st, _ = _interact_station(st, "counter_4_4", 0, step_p)
    st, _ = _interact_station(st, "veggies_2_0", 0, step_p)  # tomato
    st, _ = _interact_station(st, "counter_4_4", 0, step_p)
    assert int(st.plate_count[STATION_ID_TO_IDX["counter_4_4"]]) == 0

    # Relaxed plate filter accepts it and wrong serve increments METRIC_WRONG_SERVE
    params_loose = JaxSimParams(randomize_spawn=False, strict_plate_filter=False)
    step_l = jax.jit(lambda s, a: step_sim(s, a, params_loose))
    st_l = reset_sim(DISH_TO_IDX["simple_tomato_soup"], params_loose)
    st_l, _ = _interact_station(st_l, "plates_5_1", 0, step_l)
    st_l, _ = _interact_station(st_l, "counter_4_4", 0, step_l)
    st_l, _ = _interact_station(st_l, "veggies_2_0", 0, step_l)
    st_l, _ = _interact_station(st_l, "counter_4_4", 0, step_l)
    assert int(st_l.plate_count[STATION_ID_TO_IDX["counter_4_4"]]) == 1
    st_l, _ = _interact_station(st_l, "counter_4_4", 0, step_l)
    st_l, _ = _interact_station(st_l, "serve_5_2", 0, step_l)
    assert int(st_l.metrics[METRIC_WRONG_SERVE]) == 1
    assert bool(st_l.terminated) is False


def test_randomize_spawn_shift_handover_and_tasting_menu() -> None:
    p_rand = JaxSimParams(seed=0, randomize_spawn=True, shift_handover=True)
    s0 = reset_sim(DISH_TO_IDX["beef_wellington"], p_rand)
    s1 = reset_sim(DISH_TO_IDX["beef_wellington"], p_rand, rng_state=s0.rng_state)
    assert (float(s0.chef_x), float(s0.chef_z), float(s0.chef_yaw)) != (
        float(s1.chef_x),
        float(s1.chef_z),
        float(s1.chef_yaw),
    )

    # Tasting menu has 3 courses and 5400 max steps
    st_menu = reset_sim(DISH_TO_IDX["chefs_tasting_menu"], p_rand)
    assert int(st_menu.num_courses) == 3
    assert int(st_menu.max_steps) == 5400
    assert ALL_DISH_IDS[int(st_menu.courses[0])] == TASTING_MENU_COURSES[0]
    assert ALL_DISH_IDS[int(st_menu.courses[1])] == TASTING_MENU_COURSES[1]
    assert ALL_DISH_IDS[int(st_menu.courses[2])] == TASTING_MENU_COURSES[2]
