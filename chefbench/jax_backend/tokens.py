"""Static integer vocabulary and recipe/layout lookup tables for Pure-JAX ChefBench-3D."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import jax
import jax.numpy as jnp
import numpy as np

from ..layout import (
    KITCHEN_STATIONS,
    WALK_MAX_X,
    WALK_MAX_Z,
    WALK_MIN_X,
    WALK_MIN_Z,
)
from ..recipes import (
    _VALID_PREFIXES,
    BASE_INGREDIENTS,
    COOK_RULES,
    COUNTER_COMBINE_RULES,
    RECIPES,
    TASTING_MENU_COURSES,
    WORK_TRANSFORM_RULES,
)

# Canonical dish orderings
DISH_IDS: tuple[str, ...] = tuple(RECIPES.keys())
ALL_DISH_IDS: tuple[str, ...] = DISH_IDS + ("chefs_tasting_menu",)
DISH_TO_IDX: dict[str, int] = {d: i for i, d in enumerate(ALL_DISH_IDS)}
NUM_BASE_RECIPES = len(DISH_IDS)  # 13
NUM_ALL_DISHES = len(ALL_DISH_IDS)  # 14

MAX_VESSEL_CONTENTS = 4
MAX_PLATE_ITEMS = 8
MAX_MILESTONES = 6


def build_token_vocab() -> tuple[dict[str, int], tuple[str, ...]]:
    """Build deterministic token vocabulary for Pure-JAX simulation and rendering."""
    tokens: list[str] = ["", "burnt_food"]
    seen = set(tokens)

    def add(tok: str) -> None:
        if tok and tok not in seen:
            seen.add(tok)
            tokens.append(tok)

    for k, spec in BASE_INGREDIENTS.items():
        add(k)
        if spec.needs_wash:
            add(f"washed_{k}")
        if spec.can_chop:
            add(f"chopped_{k}")

    for (a, b), res in COUNTER_COMBINE_RULES.items():
        add(a)
        add(b)
        add(res)

    for src, dst in WORK_TRANSFORM_RULES.items():
        add(src)
        add(dst)

    for (_, ings), (res, _) in COOK_RULES.items():
        for ing in ings:
            add(ing)
        add(res)

    for rec in RECIPES.values():
        for it in rec.required_plate_items:
            add(it)
        for m in rec.milestone_items:
            add(m)

    id_to_token = tuple(tokens)
    token_to_id = {tok: i for i, tok in enumerate(id_to_token)}
    return token_to_id, id_to_token


TOKEN_TO_ID, ID_TO_TOKEN = build_token_vocab()
TOKEN_NONE = 0
TOKEN_BURNT_FOOD = TOKEN_TO_ID["burnt_food"]
TOKEN_WATER = TOKEN_TO_ID["water"]
NUM_TOKENS = len(ID_TO_TOKEN)

# Slot type enum
SLOT_EMPTY = 0
SLOT_FOOD = 1
SLOT_VESSEL = 2
SLOT_PLATE = 3

# Food prep enum
PREP_RAW = 0
PREP_CHOPPED = 1
PREP_WORKED = 2
PREP_COOKED = 3
PREP_BURNT = 4
PREP_NAMES: tuple[str, ...] = ("raw", "chopped", "worked", "cooked", "burnt")

# Vessel kind enum
VESSEL_PAN = 0
VESSEL_SAUCEPAN = 1
VESSEL_POT = 2
VESSEL_OVEN_TRAY = 3

VESSEL_NAMES: tuple[str, ...] = ("pan", "saucepan", "pot", "oven_tray")
VESSEL_TO_ID: dict[str, int] = {v: i for i, v in enumerate(VESSEL_NAMES)}

# Vessel state enum
VSTATE_IDLE = 0
VSTATE_COOKING = 1
VSTATE_COOKED = 2
VSTATE_BURNT = 3

# Station kind enum
ST_COUNTER = 0
ST_CHOP = 1
ST_FRIDGE = 2
ST_VEGGIES = 3
ST_FRUITS = 4
ST_PANTRY = 5
ST_COOKWARE = 6
ST_STOVE = 7
ST_OVEN = 8
ST_SINK = 9
ST_PLATES = 10
ST_TRASH = 11
ST_SERVE = 12

STATION_KIND_MAP: dict[str, int] = {
    "counter": ST_COUNTER,
    "chop": ST_CHOP,
    "fridge": ST_FRIDGE,
    "veggies": ST_VEGGIES,
    "fruits": ST_FRUITS,
    "pantry": ST_PANTRY,
    "cookware": ST_COOKWARE,
    "stove": ST_STOVE,
    "oven": ST_OVEN,
    "sink": ST_SINK,
    "plates": ST_PLATES,
    "trash": ST_TRASH,
    "serve": ST_SERVE,
}

# Slot layout across 22 unified slots
NUM_STATIONS = len(KITCHEN_STATIONS)  # 18
HELD_SLOT = NUM_STATIONS              # 18
COOKWARE_SLOT_OFFSET = HELD_SLOT + 1  # 19 (19=pan, 20=saucepan, 21=pot)
NUM_SLOTS = COOKWARE_SLOT_OFFSET + 3  # 22

STATION_ID_TO_IDX: dict[str, int] = {st.station_id: i for i, st in enumerate(KITCHEN_STATIONS)}
STOVE_1_IDX = STATION_ID_TO_IDX["stove_1_4"]
STOVE_2_IDX = STATION_ID_TO_IDX["stove_2_4"]
OVEN_IDX = STATION_ID_TO_IDX["oven_3_4"]
SINK_IDX = STATION_ID_TO_IDX["sink_0_2"]
COOKWARE_IDX = STATION_ID_TO_IDX["cookware_0_1"]
COOK_STATION_INDICES: tuple[int, int, int] = (STOVE_1_IDX, STOVE_2_IDX, OVEN_IDX)

# 10 active item-holding stations sorted back-to-front (increasing z, then x)
ACTIVE_ITEM_STATIONS: tuple[str, ...] = tuple(
    st.station_id
    for st in sorted(
        (s for s in KITCHEN_STATIONS if s.kind in ("counter", "chop", "stove", "oven", "sink")),
        key=lambda s: (s.z, s.x),
    )
)
ACTIVE_STATION_INDICES: tuple[int, ...] = tuple(STATION_ID_TO_IDX[sid] for sid in ACTIVE_ITEM_STATIONS)
ACTIVE_SLOT_INDICES: tuple[int, ...] = ACTIVE_STATION_INDICES + (HELD_SLOT,)
HANDOVER_STATION_INDICES: tuple[int, ...] = tuple(
    STATION_ID_TO_IDX[sid] for sid in ("stove_1_4", "stove_2_4", "counter_0_4", "counter_5_4")
)

SENTINEL_TOKEN = 9999

# Metrics indices
METRIC_BURN = 0
METRIC_DIRTY_BLOCK = 1
METRIC_WRONG_SERVE = 2
METRIC_DISHES_SERVED = 3
METRIC_WASHES = 4
METRIC_CHOPS = 5
METRIC_MILESTONES = 6
NUM_METRICS = 7

# Move vectors matching Action 1..8
_SQRT2_INV = 1.0 / math.sqrt(2.0)
MOVE_VECTORS_NP = np.array(
    [
        [0.0, 0.0],                 # 0: IDLE
        [0.0, -1.0],                # 1: MOVE_N
        [_SQRT2_INV, -_SQRT2_INV],  # 2: MOVE_NE
        [1.0, 0.0],                 # 3: MOVE_E
        [_SQRT2_INV, _SQRT2_INV],   # 4: MOVE_SE
        [0.0, 1.0],                 # 5: MOVE_S
        [-_SQRT2_INV, _SQRT2_INV],  # 6: MOVE_SW
        [-1.0, 0.0],                # 7: MOVE_W
        [-_SQRT2_INV, -_SQRT2_INV], # 8: MOVE_NW
    ],
    dtype=np.float32,
)

# Arena bounds
ARENA_MIN_X = float(WALK_MIN_X)
ARENA_MAX_X = float(WALK_MAX_X)
ARENA_MIN_Z = float(WALK_MIN_Z)
ARENA_MAX_Z = float(WALK_MAX_Z)


@dataclass(frozen=True)
class JaxTables:
    """Pre-compiled static lookup tables for Pure-JAX simulation."""

    combine_lut: jnp.ndarray           # int32[N_TOKENS, N_TOKENS]
    work_transform_lut: jnp.ndarray    # int32[N_TOKENS]
    base_kind_lut: jnp.ndarray         # int32[N_TOKENS]
    can_chop_lut: jnp.ndarray          # bool[N_TOKENS]
    needs_wash_lut: jnp.ndarray        # bool[N_TOKENS]
    chopped_token_lut: jnp.ndarray     # int32[N_TOKENS]
    washed_token_lut: jnp.ndarray      # int32[N_TOKENS]

    cook_rule_vessel: jnp.ndarray      # int8[N_COOK]
    cook_rule_ings: jnp.ndarray        # int32[N_COOK, 4]
    cook_rule_result: jnp.ndarray      # int32[N_COOK]
    cook_rule_duration: jnp.ndarray    # float32[N_COOK]
    cook_rule_threshold: jnp.ndarray   # float32[N_COOK]

    prefix_vessel: jnp.ndarray         # int8[N_PREF]
    prefix_ings: jnp.ndarray           # int32[N_PREF, 4]

    recipe_req_items: jnp.ndarray      # int32[13, 8]
    recipe_req_sorted: jnp.ndarray     # int32[13, 8]
    recipe_req_len: jnp.ndarray        # int8[13]
    recipe_strict: jnp.ndarray         # bool[13]
    recipe_milestones: jnp.ndarray     # int32[13, 6]
    recipe_max_steps: jnp.ndarray      # int32[14]

    course_lists: jnp.ndarray          # int32[14, 3]
    course_counts: jnp.ndarray         # int32[14]

    station_kind: jnp.ndarray          # int8[18]
    station_pos: jnp.ndarray           # float32[18, 2]
    station_facing: jnp.ndarray        # float32[18, 2]
    station_supply_tokens: jnp.ndarray # int32[18, 4]
    station_supply_len: jnp.ndarray    # int8[18]
    move_vectors: jnp.ndarray          # float32[9, 2]


def compute_float32_step_threshold(target_sec: float, dt: float = 1.0 / 15.0) -> float:
    """Compute float32 sequential-sum threshold matching `cook_time >= target_sec` step count."""
    if target_sec <= 0.0:
        return 0.0
    t64 = 0.0
    n = 0
    while t64 < target_sec and n < 10000:
        t64 += dt
        n += 1
    dt32 = np.float32(dt)
    t32 = np.float32(0.0)
    for _ in range(max(n - 1, 0)):
        t32 = np.float32(t32 + dt32)
    prev32 = float(t32)
    cur32 = float(np.float32(t32 + dt32))
    return float(np.float32(0.5 * (prev32 + cur32)))


@lru_cache(maxsize=1)
def get_jax_tables() -> JaxTables:
    """Build and cache static JAX lookup tables from recipes.py and layout.py."""
    combine = np.zeros((NUM_TOKENS, NUM_TOKENS), dtype=np.int32)
    for (a, b), res in COUNTER_COMBINE_RULES.items():
        ia, ib, ir = TOKEN_TO_ID[a], TOKEN_TO_ID[b], TOKEN_TO_ID[res]
        combine[ia, ib] = ir
        combine[ib, ia] = ir

    work_tf = np.zeros((NUM_TOKENS,), dtype=np.int32)
    for src, dst in WORK_TRANSFORM_RULES.items():
        work_tf[TOKEN_TO_ID[src]] = TOKEN_TO_ID[dst]

    base_kind = np.arange(NUM_TOKENS, dtype=np.int32)
    can_chop = np.zeros((NUM_TOKENS,), dtype=bool)
    needs_wash = np.zeros((NUM_TOKENS,), dtype=bool)
    chopped_tok = np.arange(NUM_TOKENS, dtype=np.int32)
    washed_tok = np.arange(NUM_TOKENS, dtype=np.int32)

    for k, spec in BASE_INGREDIENTS.items():
        kid = TOKEN_TO_ID[k]
        can_chop[kid] = spec.can_chop
        needs_wash[kid] = spec.needs_wash
        if spec.needs_wash:
            wid = TOKEN_TO_ID[f"washed_{k}"]
            base_kind[wid] = kid
            can_chop[wid] = spec.can_chop
            needs_wash[wid] = True
            washed_tok[kid] = wid
            if spec.can_chop:
                chopped_tok[wid] = TOKEN_TO_ID[f"chopped_{k}"]
        if spec.can_chop:
            cid = TOKEN_TO_ID[f"chopped_{k}"]
            base_kind[cid] = kid
            needs_wash[cid] = spec.needs_wash
            chopped_tok[kid] = cid

    cook_v = []
    cook_ings = []
    cook_res = []
    cook_dur = []
    cook_thr = []
    for (vt, ings), (res, dur) in COOK_RULES.items():
        cook_v.append(VESSEL_TO_ID[vt])
        ids = sorted(TOKEN_TO_ID[t] for t in ings)
        padded = ids + [SENTINEL_TOKEN] * (MAX_VESSEL_CONTENTS - len(ids))
        cook_ings.append(padded)
        cook_res.append(TOKEN_TO_ID[res])
        cook_dur.append(float(dur))
        cook_thr.append(compute_float32_step_threshold(float(dur)))

    pref_v = []
    pref_ings = []
    for vt, prefs in _VALID_PREFIXES.items():
        vid = VESSEL_TO_ID[vt]
        for p in sorted(prefs):
            pref_v.append(vid)
            ids = sorted(TOKEN_TO_ID[t] for t in p)
            padded = ids + [SENTINEL_TOKEN] * (MAX_VESSEL_CONTENTS - len(ids))
            pref_ings.append(padded)

    req_items = np.zeros((NUM_BASE_RECIPES, MAX_PLATE_ITEMS), dtype=np.int32)
    req_sorted = np.full((NUM_BASE_RECIPES, MAX_PLATE_ITEMS), SENTINEL_TOKEN, dtype=np.int32)
    req_len = np.zeros((NUM_BASE_RECIPES,), dtype=np.int8)
    req_strict = np.zeros((NUM_BASE_RECIPES,), dtype=bool)
    milestones = np.zeros((NUM_BASE_RECIPES, MAX_MILESTONES), dtype=np.int32)
    max_steps = np.zeros((NUM_ALL_DISHES,), dtype=np.int32)
    course_lists = np.full((NUM_ALL_DISHES, 3), -1, dtype=np.int32)
    course_counts = np.ones((NUM_ALL_DISHES,), dtype=np.int32)

    for i, did in enumerate(DISH_IDS):
        spec = RECIPES[did]
        r_ids = [TOKEN_TO_ID[t] for t in spec.required_plate_items]
        req_items[i, : len(r_ids)] = r_ids
        s_ids = sorted(r_ids) + [SENTINEL_TOKEN] * (MAX_PLATE_ITEMS - len(r_ids))
        req_sorted[i, :] = s_ids
        req_len[i] = len(r_ids)
        req_strict[i] = bool(spec.strict_order)
        m_ids = [TOKEN_TO_ID[t] for t in spec.milestone_items]
        milestones[i, : len(m_ids)] = m_ids
        max_steps[i] = int(spec.recommended_max_steps)
        course_lists[i, 0] = i
        course_counts[i] = 1

    tasting_idx = DISH_TO_IDX["chefs_tasting_menu"]
    max_steps[tasting_idx] = 5400
    for c_i, c_dish in enumerate(TASTING_MENU_COURSES):
        course_lists[tasting_idx, c_i] = DISH_TO_IDX[c_dish]
    course_counts[tasting_idx] = len(TASTING_MENU_COURSES)

    st_kind = np.zeros((NUM_STATIONS,), dtype=np.int8)
    st_pos = np.zeros((NUM_STATIONS, 2), dtype=np.float32)
    st_facing = np.zeros((NUM_STATIONS, 2), dtype=np.float32)
    st_supply = np.zeros((NUM_STATIONS, 4), dtype=np.int32)
    st_supply_len = np.zeros((NUM_STATIONS,), dtype=np.int8)

    for i, st in enumerate(KITCHEN_STATIONS):
        st_kind[i] = STATION_KIND_MAP[st.kind]
        st_pos[i] = [st.x, st.z]
        st_facing[i] = [st.facing_x, st.facing_z]
        st_supply_len[i] = len(st.supply_slots)
        for j, slot_name in enumerate(st.supply_slots):
            if st.kind == "cookware":
                st_supply[i, j] = VESSEL_TO_ID[slot_name]
            else:
                st_supply[i, j] = TOKEN_TO_ID[slot_name]

    with jax.ensure_compile_time_eval():
        return JaxTables(
            combine_lut=jnp.asarray(combine),
            work_transform_lut=jnp.asarray(work_tf),
            base_kind_lut=jnp.asarray(base_kind),
            can_chop_lut=jnp.asarray(can_chop),
            needs_wash_lut=jnp.asarray(needs_wash),
            chopped_token_lut=jnp.asarray(chopped_tok),
            washed_token_lut=jnp.asarray(washed_tok),
            cook_rule_vessel=jnp.asarray(np.asarray(cook_v, dtype=np.int8)),
            cook_rule_ings=jnp.asarray(np.asarray(cook_ings, dtype=np.int32)),
            cook_rule_result=jnp.asarray(np.asarray(cook_res, dtype=np.int32)),
            cook_rule_duration=jnp.asarray(np.asarray(cook_dur, dtype=np.float32)),
            cook_rule_threshold=jnp.asarray(np.asarray(cook_thr, dtype=np.float32)),
            prefix_vessel=jnp.asarray(np.asarray(pref_v, dtype=np.int8)),
            prefix_ings=jnp.asarray(np.asarray(pref_ings, dtype=np.int32)),
            recipe_req_items=jnp.asarray(req_items),
            recipe_req_sorted=jnp.asarray(req_sorted),
            recipe_req_len=jnp.asarray(req_len),
            recipe_strict=jnp.asarray(req_strict),
            recipe_milestones=jnp.asarray(milestones),
            recipe_max_steps=jnp.asarray(max_steps),
            course_lists=jnp.asarray(course_lists),
            course_counts=jnp.asarray(course_counts),
            station_kind=jnp.asarray(st_kind),
            station_pos=jnp.asarray(st_pos),
            station_facing=jnp.asarray(st_facing),
            station_supply_tokens=jnp.asarray(st_supply),
            station_supply_len=jnp.asarray(st_supply_len),
            move_vectors=jnp.asarray(MOVE_VECTORS_NP),
        )
