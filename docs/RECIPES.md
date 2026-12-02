# Guide to Preparing the 13 Dishes in ChefBench-3D

> **General handling notes:**
> - `fish` and `rice` are ingredients that must be washed at the sink (`sink`, press `WORK`) before being chopped or cooked (except `rice` in `mushroom_risotto` and `seafood_meat_paella`, which use dry rice directly).
> - Cookware (`pan`, `saucepan`, `pot`) becomes dirty after cooked food is poured or scooped out; take it to the `sink` and press `WORK` to wash it clean before reusing it.
> - Cooked food left beyond the grace period (`2.8s`) turns into `burnt_food` — it must be discarded at the `trash` and the cookware washed again.
> - Dishes marked **"Mandatory plating order"** require the components to be placed on the plate in exactly the order listed.

---

## 1. `simple_tomato_soup` — Tomato Soup *(Tier 0 · 5 steps)*
1. Take `tomato` and `onion` from `veggies`, place them one at a time on the cutting board (`chop`) and press `WORK` to chop them into `chopped_tomato` and `chopped_onion`.
2. Take a **Pot** from `cookware` and place it on the stove (`stove`).
3. Put `chopped_tomato`, `chopped_onion` and `water` (taken from the `sink`) into the **Pot** and cook for `4.5s` to make `simple_tomato_soup_cooked`.
4. Ladle `simple_tomato_soup_cooked` onto a **Plate** (taken from `plates`).
5. Carry the plate to the `serve` counter to deliver the dish.

---

## 2. `tarte_tatin` — Upside-Down Caramel Apple Tart *(Tier 1 · 7 steps)*
1. Make `pastry_sheet` on the counter (`counter`): combine `flour` + `water` into `dough`, then combine it with `milk` to make `pastry_sheet`.
2. Chop `apple` on the cutting board (`chop`) into `chopped_apple`.
3. Place a **Pan** on the stove, put in `chopped_apple`, `lemon` and `milk`, and cook for `4.5s` to make `caramel_apple`.
4. Combine `caramel_apple` + `pastry_sheet` on the counter into `raw_tarte_tatin` (or put `caramel_apple` and `pastry_sheet` directly into the **Oven**).
5. Bake in the **Oven** for `6.0s` to make `baked_tarte_tatin`.
6. Place `baked_tarte_tatin` on a **Plate** and carry it to `serve`.

---

## 3. `golden_stew_rice` — Rice with Braised Meat and Vegetable Sauce *(Tier 1 · 8 steps · Mandatory plating order)*
1. Take `rice` and wash it at the `sink` (`WORK`) to make `washed_rice`.
2. Place a **Pot** on the stove, put in `washed_rice` + `water` and cook for `5.5s` to make `steamed_rice`; ladle it onto a **Plate** *(component 1)*.
3. Chop `meat` into `chopped_meat` and sear it in a **Pan** for `4.0s` to make `seared_meat` (or sear whole `meat` for `4.5s`).
4. Chop `tomato` and `onion`; place a **Saucepan** on the stove, put in `chopped_tomato` + `chopped_onion` and cook for `4.5s` to make `tomato_sauce`.
5. Chop `carrot` into `chopped_carrot`; add `seared_meat` and `chopped_carrot` to the **Saucepan** containing the `tomato_sauce` and braise for `5.5s` to make `ragu`.
6. Pour the `ragu` over the **Plate** already holding the `steamed_rice` *(component 2)*, then carry it to `serve`.

---

## 4. `citrus_cream_fish` — Pan-Seared Fish with Lemon Cream Sauce and Carrots *(Tier 1 · 8 steps)*
1. Wash `fish` at the `sink` (`WORK`), then chop it on the cutting board into `chopped_fish`.
2. Sear `chopped_fish` in a **Pan** for `3.5s` to make `seared_fish` → put it on a **Plate**.
3. Wash the **Pan** at the `sink` (`WORK`) and place it back on the stove.
4. Chop `carrot` into `chopped_carrot` and sauté it in the **Pan** for `3.5s` to make `sauteed_carrot` → put it on the **Plate**.
5. Place a **Saucepan** on the stove, put in `flour` + `milk` + `lemon` and cook for `4.5s` to make `citrus_bechamel` (or cook `flour + milk` for `4.5s` into `bechamel`, then add `lemon` for `3.0s`).
6. Drizzle `citrus_bechamel` over the **Plate**, then carry it to `serve`.

---

## 5. `scratch_ramen` — Ramen from Scratch *(Tier 2 · 11 steps · Mandatory plating order)*
1. Place `flour` and `egg` on the cutting board (`chop`) and combine them into `raw_pasta`, then keep pressing `WORK` on the board to roll it into `fresh_pasta`.
2. Boil `fresh_pasta` + `water` in a **Pot** for `4.0s` to make `boiled_pasta` → ladle it onto a **Plate** *(component 1)*.
3. Wash the **Pot** at the `sink` (`WORK`).
4. Chop `onion` and `carrot`; put `meat` + `chopped_onion` + `chopped_carrot` + `water` into the **Pot** and simmer for `7.0s` to make `stock_meat` → pour it onto the **Plate** *(component 2)*.
5. Sear `meat` (`4.5s`, or `chopped_meat` `4.0s`) in a **Pan** to make `seared_meat` → place it on the **Plate** *(component 3)*.
6. Chop `mushroom` into `chopped_mushroom` → place it on the **Plate** *(component 4)*.
7. Boil `egg` + `water` in a **Saucepan** for `3.5s` to make `soft_egg` → place it on the **Plate** *(component 5)*, then carry it to `serve`.

---

## 6. `mushroom_risotto` — Mushroom Risotto in Broth *(Tier 2 · 11 steps)*
1. Chop `onion`, `carrot` and `mushroom` into `chopped_onion`, `chopped_carrot` and `chopped_mushroom`.
2. Cook `chopped_onion` + `chopped_carrot` + `water` in a **Pot** for `6.0s` to make `stock_veg`.
3. Sauté `chopped_mushroom` + `chopped_onion` in a **Pan** for `5.0s` to make `duxelles`.
4. Place a **Saucepan** on the stove, put in `rice` (dry rice, unwashed) + `stock_veg` and cook for `4.5s` to make `risotto_simmer`.
5. Add `duxelles`, `milk` and `lemon` to the **Saucepan** containing the `risotto_simmer` and cook for another `4.0s` to make `mushroom_risotto_cooked`.
6. Ladle `mushroom_risotto_cooked` onto a **Plate**, then carry it to `serve`.

---

## 7. `french_fruit_tart` — French Fruit Tart *(Tier 2 · 12 steps · Mandatory plating order)*
1. Make `pastry_sheet` (`flour + water` → `dough`, `+ milk` → `pastry_sheet`), put it in the **Oven** and bake for `6.0s` to make `baked_tart_shell` → place it on a **Plate** *(component 1)*.
2. Place a **Saucepan** on the stove and cook `egg` + `flour` + `milk` for `5.0s` to make `custard` → put it on the **Plate** *(component 2)*.
3. Wash the **Saucepan** at the `sink` (`WORK`).
4. Chop `apple` → `chopped_apple` *(component 3)* and chop `berry` → `chopped_berry` *(component 4)*, placing them on the **Plate** one after the other.
5. Chop another portion of `berry` into `chopped_berry`; cook `chopped_berry` + `lemon` in the **Saucepan** for `4.0s` to make `fruit_glaze`.
6. Drizzle `fruit_glaze` over the **Plate** *(component 5)*, then carry it to `serve`.

---

## 8. `seafood_bouillabaisse` — French Seafood Soup with Toasted Bread *(Tier 2 · 12 steps)*
1. Combine `flour` + `water` on the counter into `dough`, bake in the **Oven** for `5.5s` to make `baked_bread` → place it on a **Plate**.
2. Chop `tomato` and `onion`; cook `chopped_tomato` + `chopped_onion` in a **Saucepan** for `4.5s` to make `tomato_sauce`.
3. Wash `fish` at the `sink` to make `washed_fish`; chop `onion` and `carrot`. Put `washed_fish` + `chopped_onion` + `chopped_carrot` + `water` into a **Pot** and simmer for `7.0s` to make `stock_fish`.
4. Wash and chop another portion of `fish` into `chopped_fish`.
5. Add `tomato_sauce` and `chopped_fish` to the **Pot** containing the `stock_fish` and cook for `4.5s` to make `bouillabaisse_soup` → ladle it onto the **Plate**.
6. Take `lemon` and place it on the **Plate**, then carry it to `serve`.

---

## 9. `seafood_meat_paella` — Seafood and Meat Paella *(Tier 2 · 12 steps)*
1. Chop `onion` and `carrot`; cook `chopped_onion` + `chopped_carrot` + `water` in a **Pot** for `6.0s` to make `stock_veg`.
2. Chop `meat` into `chopped_meat`; wash and chop `fish` into `chopped_fish`.
3. Sear `chopped_meat` + `chopped_fish` in a **Pan** for `4.5s` to make `seared_surf_turf` → put it on a **Plate**.
4. Chop `tomato` and `onion`; place a **Saucepan** on the stove, put in `chopped_tomato` + `chopped_onion` + `rice` (dry rice) + `stock_veg` and cook for `5.5s` to make `paella_base` → put it on the **Plate**.
5. Take `lemon` and place it on the **Plate**, then carry it to `serve`.

---

## 10. `royal_mille_feuille` — Mille-Feuille with Berry Cream *(Tier 3 · 14 steps · Mandatory plating order)*
1. **Layer 1 — Pastry 1:** Make `pastry_sheet` (`flour + water + milk`), put it in the **Oven** together with `egg` (or combine them into `raw_mille_pastry` and then bake) for `6.0s` to make `baked_mille_pastry` → place it on a **Plate** *(component 1)*.
2. **Layer 1 — Cream & berries:** Cook `egg` + `flour` + `milk` in a **Saucepan** for `5.0s` to make `custard` → put it on the **Plate** *(component 2)*; wash the **Saucepan** at the `sink`. Chop `berry` → `chopped_berry` *(component 3)* and place it on the **Plate**.
3. **Layer 2 — Pastry 2:** Make a new `pastry_sheet` and bake it with `egg` in the **Oven** for `6.0s` to make `baked_mille_pastry` → place it on the **Plate** *(component 4)*.
4. **Layer 2 — Cream & apple:** Cook a second batch of `custard` (`egg + flour + milk`, `5.0s`) in the **Saucepan** → put it on the **Plate** *(component 5)*; wash the **Saucepan**. Chop `apple` → `chopped_apple` *(component 6)* and place it on the **Plate**.
5. **Topping:** Chop `berry` → `chopped_berry` and cook it with `lemon` in the **Saucepan** for `4.0s` to make `fruit_glaze` → drizzle it over the **Plate** *(component 7)*, then carry it to `serve`.

---

## 11. `lasagna_bolognese` — Traditional Lasagna Bolognese *(Tier 3 · 15 steps)*
1. Make `fresh_pasta` (`flour + egg` → `raw_pasta` → `WORK` on the cutting board), boil it with `water` in a **Pot** for `4.0s` to make `boiled_pasta`, then pour it out onto the counter (`WORK`).
2. Chop `meat` → `chopped_meat` and sear it in a **Pan** for `4.0s` to make `seared_meat`.
3. Chop `tomato`, `onion` and `carrot`; cook `chopped_tomato` + `chopped_onion` in a **Saucepan** for `4.5s` to make `tomato_sauce`, then add `seared_meat` + `chopped_carrot` and cook for another `5.5s` to make `ragu`.
4. Wash the **Saucepan** at the `sink`, then cook `flour` + `milk` for `4.5s` to make `bechamel`.
5. Assemble on the counter: combine `boiled_pasta` + `ragu` into `lasagna_layer_1`, then add `+ bechamel` to make `raw_lasagna` *(or combine `ragu + bechamel` → `lasagna_sauce_mix`, then `+ boiled_pasta`)*.
6. Put `raw_lasagna` in the **Oven** and bake for `6.5s` to make `baked_lasagna` → place it on a **Plate** and carry it to `serve`.

---

## 12. `beef_wellington` — Beef Wellington *(Tier 3 · 16 steps · Mandatory plating order)*
1. Chop `mushroom` and `onion`; sauté them in a **Pan** for `5.0s` to make `duxelles`, pour it out onto the counter (`WORK`), then wash the **Pan** at the `sink`.
2. Sear `meat` (`4.5s`, or `chopped_meat` `4.0s`) in the **Pan** to make `seared_meat`.
3. Make `pastry_sheet` on the counter (`flour + water` → `dough`, `+ milk` → `pastry_sheet`).
4. Wrap on the counter: combine `pastry_sheet` + `duxelles` → `wellington_base`, then add `+ seared_meat` → `wellington_rolled` *(or `duxelles + seared_meat` → `meat_duxelles`, `+ pastry_sheet` → `wellington_rolled`)*, then add `egg` → `raw_wellington`.
5. Bake `raw_wellington` in the **Oven** for `7.0s` to make `baked_wellington` → place it on a **Plate** *(component 1)*.
6. Chop `onion` and `carrot`; cook `meat` + `chopped_onion` + `chopped_carrot` + `water` in a **Pot** for `7.0s` to make `stock_meat`.
7. Strain `stock_meat` into a **Saucepan** and reduce it for `4.5s` to make `reduced_stock` → drizzle it over the **Plate** *(component 2)*, then carry it to `serve`.

---

## 13. `imperial_surf_turf_pie` — Two-Layer Seafood and Meat Pie *(Tier 3 · 17 steps)*
1. Make two sheets of `pastry_sheet` (`flour + water + milk`), then combine `pastry_sheet` + `pastry_sheet` on the counter into `double_pastry`.
2. **Surf filling:** Wash and chop `fish` into `chopped_fish`; cook `chopped_fish` + `flour` + `milk` + `lemon` in a **Saucepan** for `5.0s` to make `surf_filling` *(or cook in sequence via `bechamel` → `citrus_bechamel`)*. Wash the **Saucepan** at the `sink`.
3. **Turf filling:** Chop `mushroom`, `onion`, `meat` and `carrot`; sauté `chopped_mushroom` + `chopped_onion` in a **Pan** for `5.0s` to make `duxelles`, then add `chopped_meat` + `chopped_carrot` and cook for another `5.0s` to make `turf_filling`.
4. **Assemble & bake:** Combine `double_pastry` + `surf_filling` → `pie_layer_1`, then add `+ turf_filling` → `pie_filled` *(or combine `surf_filling + turf_filling` → `surf_turf_mix`, then `+ double_pastry` → `pie_filled`)*, then add `egg` → `raw_surf_turf_pie`. Bake in the **Oven** for `7.0s` to make `baked_surf_turf_pie` → place it on a **Plate**.
5. **Side sauce:** Chop `apple` and `tomato`; cook `chopped_apple` + `chopped_tomato` + `lemon` in a **Saucepan** for `4.0s` to make `apple_chutney` → place it on the **Plate**, then carry it to `serve`.