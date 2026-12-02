"""Declarative multi-stage recipe DAG, sub-recipes, and 12 long-horizon dishes + 3-course menu."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BaseIngredientSpec:
    kind: str
    station_kind: str
    can_chop: bool
    needs_wash: bool = False


BASE_INGREDIENTS: dict[str, BaseIngredientSpec] = {
    "meat": BaseIngredientSpec("meat", "fridge", can_chop=True, needs_wash=False),
    "fish": BaseIngredientSpec("fish", "fridge", can_chop=True, needs_wash=True),
    "tomato": BaseIngredientSpec("tomato", "veggies", can_chop=True, needs_wash=False),
    "onion": BaseIngredientSpec("onion", "veggies", can_chop=True, needs_wash=False),
    "carrot": BaseIngredientSpec("carrot", "veggies", can_chop=True, needs_wash=False),
    "mushroom": BaseIngredientSpec("mushroom", "veggies", can_chop=True, needs_wash=False),
    "apple": BaseIngredientSpec("apple", "fruits", can_chop=True, needs_wash=False),
    "berry": BaseIngredientSpec("berry", "fruits", can_chop=True, needs_wash=False),
    "lemon": BaseIngredientSpec("lemon", "fruits", can_chop=False, needs_wash=False),
    "flour": BaseIngredientSpec("flour", "pantry", can_chop=False, needs_wash=False),
    "rice": BaseIngredientSpec("rice", "pantry", can_chop=False, needs_wash=True),
    "milk": BaseIngredientSpec("milk", "pantry", can_chop=False, needs_wash=False),
    "egg": BaseIngredientSpec("egg", "pantry", can_chop=False, needs_wash=False),
    "water": BaseIngredientSpec("water", "sink", can_chop=False, needs_wash=False),
}


# Binary counter/board combine rules: tuple(sorted((token_a, token_b))) -> result_token
_RAW_COUNTER_COMBINE_RULES: dict[tuple[str, str], str] = {
    ("flour", "water"): "dough",
    ("dough", "milk"): "pastry_sheet",
    ("egg", "flour"): "raw_pasta",
    ("caramel_apple", "pastry_sheet"): "raw_tarte_tatin",
    ("egg", "pastry_sheet"): "raw_mille_pastry",
    # Lasagna assembly
    ("boiled_pasta", "ragu"): "lasagna_layer_1",
    ("bechamel", "lasagna_layer_1"): "raw_lasagna",
    ("bechamel", "ragu"): "lasagna_sauce_mix",
    ("boiled_pasta", "lasagna_sauce_mix"): "raw_lasagna",
    # Beef Wellington assembly
    ("duxelles", "pastry_sheet"): "wellington_base",
    ("seared_meat", "wellington_base"): "wellington_rolled",
    ("duxelles", "seared_meat"): "meat_duxelles",
    ("meat_duxelles", "pastry_sheet"): "wellington_rolled",
    ("egg", "wellington_rolled"): "raw_wellington",
    # Imperial Surf & Turf Pie assembly
    ("pastry_sheet", "pastry_sheet"): "double_pastry",
    ("double_pastry", "surf_filling"): "pie_layer_1",
    ("pie_layer_1", "turf_filling"): "pie_filled",
    ("surf_filling", "turf_filling"): "surf_turf_mix",
    ("double_pastry", "surf_turf_mix"): "pie_filled",
    ("egg", "pie_filled"): "raw_surf_turf_pie",
}
COUNTER_COMBINE_RULES: dict[tuple[str, str], str] = {
    (min(a, b), max(a, b)): res for (a, b), res in _RAW_COUNTER_COMBINE_RULES.items()
}


# WORK transforms on chopping board for non-raw items
WORK_TRANSFORM_RULES: dict[str, str] = {
    "raw_pasta": "fresh_pasta",
}


# Cooking rules: (vessel_type, tuple(sorted(contents))) -> (result_id, cook_duration_sec)
_RAW_COOK_RULES: dict[tuple[str, tuple[str, ...]], tuple[str, float]] = {
    # Pan
    ("pan", ("chopped_apple", "lemon", "milk")): ("caramel_apple", 4.5),
    ("pan", ("chopped_meat",)): ("seared_meat", 4.0),
    ("pan", ("meat",)): ("seared_meat", 4.5),
    ("pan", ("chopped_fish",)): ("seared_fish", 3.5),
    ("pan", ("chopped_carrot",)): ("sauteed_carrot", 3.5),
    ("pan", ("chopped_mushroom", "chopped_onion")): ("duxelles", 5.0),
    ("pan", ("chopped_fish", "chopped_meat")): ("seared_surf_turf", 4.5),
    ("pan", ("chopped_carrot", "chopped_meat", "duxelles")): ("turf_filling", 5.0),
    # Pot
    ("pot", ("chopped_onion", "chopped_tomato", "water")): ("simple_tomato_soup_cooked", 4.5),
    ("pot", ("washed_rice", "water")): ("steamed_rice", 5.5),
    ("pot", ("chopped_carrot", "chopped_onion", "meat", "water")): ("stock_meat", 7.0),
    ("pot", ("chopped_carrot", "chopped_onion", "washed_fish", "water")): ("stock_fish", 7.0),
    ("pot", ("chopped_carrot", "chopped_onion", "water")): ("stock_veg", 6.0),
    ("pot", ("fresh_pasta", "water")): ("boiled_pasta", 4.0),
    ("pot", ("chopped_fish", "stock_fish", "tomato_sauce")): ("bouillabaisse_soup", 4.5),
    # Saucepan
    ("saucepan", ("chopped_tomato", "chopped_onion")): ("tomato_sauce", 4.5),
    ("saucepan", ("chopped_carrot", "seared_meat", "tomato_sauce")): ("ragu", 5.5),
    ("saucepan", ("flour", "milk")): ("bechamel", 4.5),
    ("saucepan", ("bechamel", "lemon")): ("citrus_bechamel", 3.0),
    ("saucepan", ("flour", "lemon", "milk")): ("citrus_bechamel", 4.5),
    ("saucepan", ("chopped_fish", "citrus_bechamel")): ("surf_filling", 4.0),
    ("saucepan", ("bechamel", "chopped_fish", "lemon")): ("surf_filling", 4.5),
    ("saucepan", ("chopped_fish", "flour", "lemon", "milk")): ("surf_filling", 5.0),
    ("saucepan", ("egg", "flour", "milk")): ("custard", 5.0),
    ("saucepan", ("chopped_berry", "lemon")): ("fruit_glaze", 4.0),
    ("saucepan", ("egg", "water")): ("soft_egg", 3.5),
    ("saucepan", ("rice", "stock_veg")): ("risotto_simmer", 4.5),
    ("saucepan", ("duxelles", "lemon", "milk", "risotto_simmer")): ("mushroom_risotto_cooked", 4.0),
    ("saucepan", ("chopped_onion", "chopped_tomato", "rice", "stock_veg")): ("paella_base", 5.5),
    ("saucepan", ("stock_meat",)): ("reduced_stock", 4.5),
    ("saucepan", ("chopped_apple", "chopped_tomato", "lemon")): ("apple_chutney", 4.0),
    # Oven
    ("oven_tray", ("raw_tarte_tatin",)): ("baked_tarte_tatin", 6.0),
    ("oven_tray", ("caramel_apple", "pastry_sheet")): ("baked_tarte_tatin", 6.0),
    ("oven_tray", ("pastry_sheet",)): ("baked_tart_shell", 6.0),
    ("oven_tray", ("dough",)): ("baked_bread", 5.5),
    ("oven_tray", ("egg", "pastry_sheet")): ("baked_mille_pastry", 6.0),
    ("oven_tray", ("raw_mille_pastry",)): ("baked_mille_pastry", 6.0),
    ("oven_tray", ("raw_lasagna",)): ("baked_lasagna", 6.5),
    ("oven_tray", ("raw_wellington",)): ("baked_wellington", 7.0),
    ("oven_tray", ("raw_surf_turf_pie",)): ("baked_surf_turf_pie", 7.0),
}
COOK_RULES: dict[tuple[str, tuple[str, ...]], tuple[str, float]] = {
    (vt, tuple(sorted(ings))): val for (vt, ings), val in _RAW_COOK_RULES.items()
}


# Precomputed valid ingredient sets per vessel type so we can accept partial additions cleanly
_VALID_PREFIXES: dict[str, set[tuple[str, ...]]] = {
    "pan": set(),
    "saucepan": set(),
    "pot": set(),
    "oven_tray": set(),
}


def _build_prefixes() -> None:
    from itertools import combinations

    for (vtype, key_tuple) in COOK_RULES:
        n = len(key_tuple)
        for r in range(1, n + 1):
            for sub in combinations(key_tuple, r):
                _VALID_PREFIXES[vtype].add(tuple(sorted(sub)))


_build_prefixes()


def is_valid_vessel_addition(vessel_type: str, current_contents: list[str], new_token: str) -> bool:
    """Return True if adding `new_token` keeps `vessel_type` on a valid COOK_RULES prefix."""
    candidate = tuple(sorted([*current_contents, new_token]))
    return candidate in _VALID_PREFIXES.get(vessel_type, set())


def match_cook_rule(vessel_type: str, contents: list[str]) -> tuple[str, float] | None:
    """Return (result_id, cook_duration_sec) if `contents` exactly matches a COOK_RULES entry."""
    return COOK_RULES.get((vessel_type, tuple(sorted(contents))))


@dataclass(frozen=True)
class RecipeSpec:
    dish_id: str
    name: str
    tier: int
    step_count: int
    required_plate_items: tuple[str, ...]
    strict_order: bool
    milestone_items: tuple[str, ...]
    visual_model: str
    recommended_max_steps: int


RECIPES: dict[str, RecipeSpec] = {
    "simple_tomato_soup": RecipeSpec(
        dish_id="simple_tomato_soup",
        name="Simple Tomato Soup",
        tier=0,
        step_count=5,
        required_plate_items=("simple_tomato_soup_cooked",),
        strict_order=False,
        milestone_items=("chopped_tomato", "chopped_onion", "simple_tomato_soup_cooked"),
        visual_model="dish_simple_tomato_soup",
        recommended_max_steps=900,
    ),
    "tarte_tatin": RecipeSpec(
        dish_id="tarte_tatin",
        name="Tarte Tatin",
        tier=1,
        step_count=7,
        required_plate_items=("baked_tarte_tatin",),
        strict_order=False,
        milestone_items=("pastry_sheet", "caramel_apple", "baked_tarte_tatin"),
        visual_model="dish_tarte_tatin",
        recommended_max_steps=1500,
    ),
    "golden_stew_rice": RecipeSpec(
        dish_id="golden_stew_rice",
        name="Golden Stew Rice",
        tier=1,
        step_count=8,
        required_plate_items=("steamed_rice", "ragu"),
        strict_order=True,
        milestone_items=("steamed_rice", "seared_meat", "tomato_sauce", "ragu"),
        visual_model="dish_golden_stew_rice",
        recommended_max_steps=1650,
    ),
    "citrus_cream_fish": RecipeSpec(
        dish_id="citrus_cream_fish",
        name="Citrus Cream Fish",
        tier=1,
        step_count=8,
        required_plate_items=("seared_fish", "sauteed_carrot", "citrus_bechamel"),
        strict_order=False,
        milestone_items=("seared_fish", "sauteed_carrot", "citrus_bechamel"),
        visual_model="dish_citrus_cream_fish",
        recommended_max_steps=1650,
    ),
    "scratch_ramen": RecipeSpec(
        dish_id="scratch_ramen",
        name="Scratch Ramen",
        tier=2,
        step_count=11,
        required_plate_items=("boiled_pasta", "stock_meat", "seared_meat", "chopped_mushroom", "soft_egg"),
        strict_order=True,
        milestone_items=("fresh_pasta", "boiled_pasta", "stock_meat", "seared_meat", "soft_egg"),
        visual_model="dish_scratch_ramen",
        recommended_max_steps=2100,
    ),
    "mushroom_risotto": RecipeSpec(
        dish_id="mushroom_risotto",
        name="Mushroom Risotto",
        tier=2,
        step_count=11,
        required_plate_items=("mushroom_risotto_cooked",),
        strict_order=False,
        milestone_items=("stock_veg", "duxelles", "risotto_simmer", "mushroom_risotto_cooked"),
        visual_model="dish_mushroom_risotto",
        recommended_max_steps=2100,
    ),
    "french_fruit_tart": RecipeSpec(
        dish_id="french_fruit_tart",
        name="French Fruit Tart",
        tier=2,
        step_count=12,
        required_plate_items=("baked_tart_shell", "custard", "chopped_apple", "chopped_berry", "fruit_glaze"),
        strict_order=True,
        milestone_items=("pastry_sheet", "baked_tart_shell", "custard", "fruit_glaze"),
        visual_model="dish_french_fruit_tart",
        recommended_max_steps=2250,
    ),
    "seafood_bouillabaisse": RecipeSpec(
        dish_id="seafood_bouillabaisse",
        name="Seafood Bouillabaisse",
        tier=2,
        step_count=12,
        required_plate_items=("bouillabaisse_soup", "lemon", "baked_bread"),
        strict_order=False,
        milestone_items=("baked_bread", "stock_fish", "tomato_sauce", "bouillabaisse_soup"),
        visual_model="dish_seafood_bouillabaisse",
        recommended_max_steps=2250,
    ),
    "seafood_meat_paella": RecipeSpec(
        dish_id="seafood_meat_paella",
        name="Seafood & Meat Paella",
        tier=2,
        step_count=12,
        required_plate_items=("paella_base", "seared_surf_turf", "lemon"),
        strict_order=False,
        milestone_items=("stock_veg", "seared_surf_turf", "paella_base"),
        visual_model="dish_seafood_meat_paella",
        recommended_max_steps=2250,
    ),
    "royal_mille_feuille": RecipeSpec(
        dish_id="royal_mille_feuille",
        name="Royal Mille-Feuille",
        tier=3,
        step_count=14,
        required_plate_items=(
            "baked_mille_pastry",
            "custard",
            "chopped_berry",
            "baked_mille_pastry",
            "custard",
            "chopped_apple",
            "fruit_glaze",
        ),
        strict_order=True,
        milestone_items=("baked_mille_pastry", "custard", "fruit_glaze"),
        visual_model="dish_royal_mille_feuille",
        recommended_max_steps=2700,
    ),
    "lasagna_bolognese": RecipeSpec(
        dish_id="lasagna_bolognese",
        name="Lasagna Bolognese",
        tier=3,
        step_count=15,
        required_plate_items=("baked_lasagna",),
        strict_order=False,
        milestone_items=("boiled_pasta", "tomato_sauce", "ragu", "bechamel", "baked_lasagna"),
        visual_model="dish_lasagna_bolognese",
        recommended_max_steps=2700,
    ),
    "beef_wellington": RecipeSpec(
        dish_id="beef_wellington",
        name="Beef Wellington",
        tier=3,
        step_count=16,
        required_plate_items=("baked_wellington", "reduced_stock"),
        strict_order=True,
        milestone_items=("duxelles", "seared_meat", "pastry_sheet", "baked_wellington", "stock_meat", "reduced_stock"),
        visual_model="dish_beef_wellington",
        recommended_max_steps=3000,
    ),
    "imperial_surf_turf_pie": RecipeSpec(
        dish_id="imperial_surf_turf_pie",
        name="Imperial Surf & Turf Pie",
        tier=3,
        step_count=17,
        required_plate_items=("baked_surf_turf_pie", "apple_chutney"),
        strict_order=False,
        milestone_items=("surf_filling", "duxelles", "turf_filling", "baked_surf_turf_pie", "apple_chutney"),
        visual_model="dish_imperial_surf_turf_pie",
        recommended_max_steps=3200,
    ),
}

TASTING_MENU_COURSES: tuple[str, ...] = (
    "seafood_bouillabaisse",
    "beef_wellington",
    "french_fruit_tart",
)


def get_dish_order_list(dish_id: str) -> tuple[str, ...]:
    """Return ordered tuple of dishes to serve for `dish_id` (supports single dish or 3-course menu)."""
    if dish_id == "chefs_tasting_menu":
        return TASTING_MENU_COURSES
    if dish_id in RECIPES:
        return (dish_id,)
    raise KeyError(f"Unknown dish_id: {dish_id}")


def plate_matches_recipe(plate_items: list[str], recipe: RecipeSpec) -> bool:
    """Return True if `plate_items` satisfies `recipe.required_plate_items`."""
    req = list(recipe.required_plate_items)
    if recipe.strict_order:
        return list(plate_items) == req
    return sorted(plate_items) == sorted(req)


def plate_can_accept(plate_items: list[str], new_token: str, recipe: RecipeSpec) -> bool:
    """Return True if adding `new_token` keeps `plate_items` on a valid path toward `recipe`."""
    req = list(recipe.required_plate_items)
    if recipe.strict_order:
        idx = len(plate_items)
        return idx < len(req) and req[idx] == new_token
    if len(plate_items) >= len(req):
        return False
    # Multiset check
    remaining = list(req)
    for it in plate_items:
        if it not in remaining:
            return False
        remaining.remove(it)
    return new_token in remaining
