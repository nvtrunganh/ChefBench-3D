"""Pre-built 3D mesh & color library for dishes, cookware, lids, and ingredient prep states."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import trimesh
from trimesh.transformations import euler_matrix, rotation_matrix

from .layout import KITCHEN_STATIONS

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(__file__).resolve().parent / "assets" / "models"


def load_glb_tris(glb_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a .glb file into (world_triangles [N,3,3] float32, face_rgb [N,3] float32)."""
    scene = trimesh.load(glb_path, force="scene")
    tri_chunks: list[np.ndarray] = []
    col_chunks: list[np.ndarray] = []
    for node_name in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node_name]
        geom = scene.geometry[geom_name]
        mat = getattr(geom.visual, "material", None)
        color = getattr(mat, "baseColorFactor", [200, 200, 200, 255])
        rgb = np.asarray(color[:3], dtype=np.float32)
        if rgb.max() > 1.0:
            rgb = rgb / 255.0
        vh = np.hstack([geom.vertices, np.ones((len(geom.vertices), 1))])
        vw = (transform @ vh.T).T[:, :3]
        tris = vw[geom.faces].astype(np.float32)
        tri_chunks.append(tris)
        col_chunks.append(np.tile(rgb, (len(tris), 1)))
    return np.concatenate(tri_chunks, axis=0), np.concatenate(col_chunks, axis=0)


def transform_tris_yaw(tris: np.ndarray, x: float, y: float, z: float, yaw: float) -> np.ndarray:
    """Rotate triangles around +Y by `yaw` and translate to (x, y, z)."""
    c = float(np.cos(yaw))
    s = float(np.sin(yaw))
    m = np.array(
        [
            [c, 0.0, s, x],
            [0.0, 1.0, 0.0, y],
            [-s, 0.0, c, z],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    v = tris.reshape(-1, 3)
    vh = np.hstack([v, np.ones((len(v), 1), dtype=np.float32)])
    vw = (m @ vh.T).T[:, :3]
    return vw.reshape(-1, 3, 3)


def _merge(parts: Iterable[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    t_list, c_list = zip(*parts)
    return np.concatenate(t_list, axis=0).astype(np.float32), np.concatenate(c_list, axis=0).astype(np.float32)


def _mesh_to_tris(
    mesh: trimesh.Trimesh,
    rgb: tuple[float, float, float],
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    if scale != (1.0, 1.0, 1.0):
        mesh.apply_transform(np.diag([scale[0], scale[1], scale[2], 1.0]))
    if rot != (0.0, 0.0, 0.0):
        mesh.apply_transform(euler_matrix(rot[0], rot[1], rot[2], "sxyz"))
    if pos != (0.0, 0.0, 0.0):
        mesh.apply_translation(pos)
    tris = mesh.vertices[mesh.faces].astype(np.float32)
    cols = np.tile(np.array(rgb, dtype=np.float32), (len(tris), 1))
    return tris, cols


def _box(
    size: tuple[float, float, float],
    pos: tuple[float, float, float],
    rgb: tuple[float, float, float],
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    return _mesh_to_tris(trimesh.creation.box(extents=size), rgb=rgb, pos=pos, rot=rot)


def _cyl_y(
    radius: float,
    height: float,
    pos: tuple[float, float, float],
    rgb: tuple[float, float, float],
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    sections: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    m = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    m.apply_transform(rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0]))
    return _mesh_to_tris(m, rgb=rgb, pos=pos, rot=rot)


def _sphere(
    radius: float,
    pos: tuple[float, float, float],
    rgb: tuple[float, float, float],
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    subdivisions: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    return _mesh_to_tris(m, rgb=rgb, pos=pos, scale=scale)


def _cone_y(
    radius: float,
    height: float,
    pos: tuple[float, float, float],
    rgb: tuple[float, float, float],
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    sections: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    m = trimesh.creation.cone(radius=radius, height=height, sections=sections)
    m.apply_transform(rotation_matrix(-np.pi / 2.0, [1.0, 0.0, 0.0]))
    return _mesh_to_tris(m, rgb=rgb, pos=pos, rot=rot)


# Rich deterministic palette used across meshes, vessel contents, and menu swatches
_FOOD_PALETTE: dict[str, tuple[float, float, float]] = {
    "meat": (0.82, 0.16, 0.16),
    "fish": (0.20, 0.68, 0.94),
    "tomato": (0.94, 0.22, 0.18),
    "onion": (0.96, 0.85, 0.42),
    "carrot": (0.98, 0.48, 0.10),
    "mushroom": (0.48, 0.32, 0.22),
    "apple": (0.88, 0.14, 0.22),
    "berry": (0.86, 0.10, 0.42),
    "lemon": (0.98, 0.86, 0.14),
    "flour": (0.96, 0.93, 0.84),
    "rice": (0.96, 0.96, 0.96),
    "milk": (0.94, 0.97, 1.00),
    "egg": (0.98, 0.92, 0.72),
    "water": (0.22, 0.78, 0.98),
    "dough": (0.95, 0.89, 0.72),
    "pastry_sheet": (0.92, 0.78, 0.45),
    "double_pastry": (0.88, 0.70, 0.34),
    "raw_pasta": (0.94, 0.80, 0.30),
    "fresh_pasta": (0.99, 0.88, 0.22),
    "boiled_pasta": (0.98, 0.90, 0.42),
    "caramel_apple": (0.78, 0.36, 0.08),
    "seared_meat": (0.50, 0.18, 0.10),
    "seared_fish": (0.45, 0.78, 0.94),
    "sauteed_carrot": (0.96, 0.56, 0.12),
    "duxelles": (0.34, 0.22, 0.14),
    "seared_surf_turf": (0.64, 0.36, 0.48),
    "turf_filling": (0.46, 0.14, 0.14),
    "surf_filling": (0.32, 0.72, 0.92),
    "simple_tomato_soup_cooked": (0.92, 0.34, 0.08),
    "steamed_rice": (0.98, 0.98, 0.98),
    "stock_meat": (0.48, 0.24, 0.10),
    "stock_fish": (0.75, 0.55, 0.28),
    "stock_veg": (0.88, 0.68, 0.20),
    "reduced_stock": (0.32, 0.14, 0.06),
    "tomato_sauce": (0.85, 0.18, 0.12),
    "ragu": (0.56, 0.16, 0.10),
    "bechamel": (0.97, 0.95, 0.84),
    "citrus_bechamel": (0.98, 0.94, 0.52),
    "custard": (0.99, 0.91, 0.44),
    "fruit_glaze": (0.78, 0.08, 0.32),
    "soft_egg": (0.98, 0.86, 0.28),
    "risotto_simmer": (0.94, 0.86, 0.48),
    "mushroom_risotto_cooked": (0.88, 0.76, 0.38),
    "paella_base": (0.92, 0.68, 0.12),
    "bouillabaisse_soup": (0.86, 0.22, 0.14),
    "apple_chutney": (0.86, 0.18, 0.28),
    # Distinct colors for every intermediate assembly & baked state
    "raw_tarte_tatin": (0.84, 0.46, 0.16),
    "raw_mille_pastry": (0.96, 0.84, 0.32),
    "lasagna_layer_1": (0.72, 0.22, 0.16),
    "lasagna_sauce_mix": (0.84, 0.52, 0.46),
    "raw_lasagna": (0.92, 0.86, 0.76),
    "wellington_base": (0.44, 0.30, 0.18),
    "meat_duxelles": (0.54, 0.20, 0.14),
    "wellington_rolled": (0.86, 0.64, 0.34),
    "raw_wellington": (0.95, 0.70, 0.18),
    "surf_turf_mix": (0.52, 0.42, 0.56),
    "pie_layer_1": (0.36, 0.72, 0.90),
    "pie_filled": (0.56, 0.20, 0.24),
    "raw_surf_turf_pie": (0.94, 0.68, 0.18),
    "baked_tarte_tatin": (0.72, 0.34, 0.08),
    "baked_tart_shell": (0.82, 0.56, 0.20),
    "baked_bread": (0.80, 0.50, 0.18),
    "baked_mille_pastry": (0.85, 0.54, 0.14),
    "baked_lasagna": (0.88, 0.36, 0.10),
    "baked_wellington": (0.78, 0.44, 0.10),
    "baked_surf_turf_pie": (0.84, 0.52, 0.12),
    "burnt_food": (0.11, 0.11, 0.13),
}


def food_color(token: str) -> tuple[float, float, float]:
    """Return normalized RGB color in [0, 1] for any ingredient, sub-recipe, or vessel token."""
    if token in _FOOD_PALETTE:
        return _FOOD_PALETTE[token]
    base = token.removeprefix("chopped_").removeprefix("washed_")
    if base in _FOOD_PALETTE:
        return _FOOD_PALETTE[base]
    if "burnt" in token:
        return (0.11, 0.11, 0.13)
    return (0.92, 0.86, 0.72)


def food_color_u8(token: str) -> tuple[int, int, int]:
    """Return 8-bit RGB color for UI swatches & cookware tokens."""
    if token == "pan":
        return (40, 45, 55)
    if token == "saucepan":
        return (217, 119, 6)
    if token == "pot":
        return (203, 213, 225)
    r, g, b = food_color(token)
    return (int(r * 255), int(g * 255), int(b * 255))


def _build_cookware_and_plates() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    meshes: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # 1. Pan (flat dark iron skillet + handle)
    meshes["vessel_pan"] = _merge([
        _cyl_y(0.215, 0.052, (0.0, 0.026, 0.0), (0.14, 0.16, 0.20), sections=16),
        _cyl_y(0.185, 0.056, (0.0, 0.029, 0.0), (0.24, 0.27, 0.32), sections=16),
        _box((0.045, 0.028, 0.20), (0.0, 0.042, 0.28), (0.12, 0.14, 0.18)),
    ])
    meshes["vessel_dirty_ring_pan"] = _cyl_y(0.14, 0.014, (0.0, 0.062, 0.0), (0.34, 0.20, 0.10), sections=12)

    # 2. Saucepan (warm copper + brass handle)
    meshes["vessel_saucepan"] = _merge([
        _cyl_y(0.175, 0.125, (0.0, 0.0625, 0.0), (0.85, 0.46, 0.06), sections=16),
        _cyl_y(0.155, 0.130, (0.0, 0.065, 0.0), (0.32, 0.26, 0.20), sections=16),
        _box((0.040, 0.026, 0.18), (0.0, 0.105, 0.23), (0.85, 0.65, 0.16)),
    ])
    meshes["vessel_dirty_ring_saucepan"] = _cyl_y(0.135, 0.016, (0.0, 0.134, 0.0), (0.34, 0.20, 0.10), sections=12)

    # 3. Pot (tall steel stockpot + twin side loop handles)
    meshes["vessel_pot"] = _merge([
        _cyl_y(0.215, 0.205, (0.0, 0.1025, 0.0), (0.76, 0.80, 0.86), sections=18),
        _cyl_y(0.195, 0.210, (0.0, 0.105, 0.0), (0.26, 0.30, 0.36), sections=18),
        _box((0.06, 0.03, 0.08), (-0.235, 0.155, 0.0), (0.25, 0.28, 0.34)),
        _box((0.06, 0.03, 0.08), (0.235, 0.155, 0.0), (0.25, 0.28, 0.34)),
    ])
    meshes["vessel_dirty_ring_pot"] = _cyl_y(0.165, 0.018, (0.0, 0.215, 0.0), (0.34, 0.20, 0.10), sections=12)

    # 4. Lids & Oven Shutter (when hide_vessel_contents=True and lid_closed=True)
    meshes["lid_pot"] = _merge([
        _cyl_y(0.228, 0.030, (0.0, 0.220, 0.0), (0.58, 0.64, 0.72), sections=18),
        _cyl_y(0.042, 0.045, (0.0, 0.250, 0.0), (0.88, 0.62, 0.16), sections=12),
    ])
    meshes["lid_saucepan"] = _merge([
        _cyl_y(0.188, 0.028, (0.0, 0.138, 0.0), (0.58, 0.64, 0.72), sections=16),
        _cyl_y(0.038, 0.040, (0.0, 0.165, 0.0), (0.88, 0.62, 0.16), sections=12),
    ])
    meshes["oven_shutter"] = _merge([
        _box((0.74, 0.065, 0.64), (0.0, 0.040, 0.0), (0.14, 0.17, 0.24)),
        _box((0.36, 0.035, 0.05), (0.0, 0.085, 0.22), (0.78, 0.82, 0.88)),
    ])

    # 5. Plate
    meshes["plate_empty"] = _merge([
        _cyl_y(0.245, 0.032, (0.0, 0.016, 0.0), (0.98, 0.98, 0.99), sections=18),
        _cyl_y(0.185, 0.036, (0.0, 0.018, 0.0), (0.82, 0.88, 0.96), sections=18),
    ])
    return meshes


def _build_raw_food_mesh(kind: str, washed: bool = False) -> tuple[np.ndarray, np.ndarray]:
    col = food_color(kind)
    if kind == "meat":
        return _merge([
            _box((0.26, 0.08, 0.18), (0.0, 0.04, 0.0), col),
            _box((0.20, 0.086, 0.032), (0.0, 0.042, -0.02), (0.98, 0.92, 0.90), rot=(0.0, 0.35, 0.0)),
        ])
    if kind == "fish":
        if washed:
            return _merge([
                _cyl_y(0.175, 0.018, (0.0, 0.009, 0.0), (0.08, 0.64, 0.94), sections=14),
                _sphere(0.10, (-0.02, 0.065, 0.0), (0.62, 0.93, 1.0), scale=(1.55, 0.55, 0.85)),
                _cone_y(0.06, 0.11, (0.14, 0.065, 0.0), (0.28, 0.78, 0.98), rot=(0.0, 0.0, -np.pi / 2.0)),
                _sphere(0.026, (-0.06, 0.125, -0.04), (0.14, 0.82, 1.0)),
                _sphere(0.024, (0.03, 0.122, 0.04), (0.14, 0.82, 1.0)),
            ])
        return _merge([
            _sphere(0.10, (-0.02, 0.055, 0.0), col, scale=(1.55, 0.55, 0.85)),
            _cone_y(0.06, 0.11, (0.14, 0.055, 0.0), (0.14, 0.52, 0.78), rot=(0.0, 0.0, -np.pi / 2.0)),
        ])
    if kind == "tomato":
        return _merge([
            _sphere(0.105, (0.0, 0.085, 0.0), col, scale=(1.05, 0.82, 1.05)),
            _cone_y(0.04, 0.04, (0.0, 0.175, 0.0), (0.14, 0.65, 0.20)),
        ])
    if kind == "onion":
        return _merge([
            _sphere(0.095, (0.0, 0.08, 0.0), col, scale=(1.0, 0.95, 1.0)),
            _cone_y(0.035, 0.06, (0.0, 0.18, 0.0), (0.72, 0.58, 0.25)),
        ])
    if kind == "carrot":
        return _merge([
            _cone_y(0.062, 0.26, (-0.01, 0.065, 0.0), col, rot=(0.0, 0.0, np.pi / 2.0)),
            _sphere(0.042, (-0.13, 0.07, 0.0), (0.14, 0.68, 0.22), scale=(1.1, 0.8, 0.8)),
        ])
    if kind == "mushroom":
        return _merge([
            _cyl_y(0.042, 0.075, (0.0, 0.038, 0.0), (0.90, 0.86, 0.78), sections=10),
            _sphere(0.105, (0.0, 0.095, 0.0), col, scale=(1.05, 0.55, 1.05)),
        ])
    if kind == "apple":
        return _merge([
            _sphere(0.10, (0.0, 0.09, 0.0), col, scale=(1.0, 0.92, 1.0)),
            _cyl_y(0.014, 0.05, (0.0, 0.185, 0.0), (0.42, 0.26, 0.12), sections=8),
            _sphere(0.035, (0.035, 0.185, 0.0), (0.16, 0.70, 0.24), scale=(1.2, 0.35, 0.7)),
        ])
    if kind == "berry":
        return _merge([
            _sphere(0.058, (-0.055, 0.055, -0.04), col),
            _sphere(0.058, (0.055, 0.055, -0.03), col),
            _sphere(0.058, (0.0, 0.055, 0.06), (0.70, 0.12, 0.48)),
            _sphere(0.050, (0.0, 0.115, 0.0), col),
        ])
    if kind == "lemon":
        return _sphere(0.092, (0.0, 0.07, 0.0), col, scale=(1.35, 0.78, 0.82))
    if kind == "flour":
        return _merge([
            _box((0.18, 0.18, 0.14), (0.0, 0.09, 0.0), col),
            _box((0.19, 0.045, 0.15), (0.0, 0.12, 0.0), (0.85, 0.62, 0.32)),
        ])
    if kind == "rice":
        if washed:
            # Bright cyan colander + glistening white washed rice + water droplets
            return _merge([
                _cyl_y(0.155, 0.075, (0.0, 0.040, 0.0), (0.08, 0.68, 0.96), sections=14),
                _sphere(0.115, (0.0, 0.088, 0.0), (1.0, 1.0, 1.0), scale=(1.0, 0.52, 0.95)),
                _sphere(0.025, (-0.05, 0.148, -0.03), (0.18, 0.84, 1.0)),
                _sphere(0.022, (0.05, 0.145, 0.04), (0.18, 0.84, 1.0)),
            ])
        return _merge([
            _box((0.19, 0.12, 0.14), (0.0, 0.06, 0.0), (0.76, 0.56, 0.34)),
            _sphere(0.095, (0.0, 0.11, 0.0), (0.94, 0.90, 0.78), scale=(1.0, 0.55, 0.85)),
        ])
    if kind == "milk":
        return _merge([
            _cyl_y(0.072, 0.18, (0.0, 0.09, 0.0), col, sections=12),
            _cyl_y(0.042, 0.05, (0.0, 0.195, 0.0), (0.22, 0.52, 0.92), sections=10),
        ])
    if kind == "egg":
        return _sphere(0.088, (0.0, 0.075, 0.0), col, scale=(0.88, 1.15, 0.88))
    if kind == "water":
        return _merge([
            _cyl_y(0.115, 0.075, (0.0, 0.038, 0.0), (0.85, 0.92, 0.98), sections=12),
            _cyl_y(0.098, 0.025, (0.0, 0.075, 0.0), col, sections=12),
        ])
    return _cyl_y(0.12, 0.08, (0.0, 0.04, 0.0), col)


def _build_chopped_mesh(kind: str) -> tuple[np.ndarray, np.ndarray]:
    col = food_color(kind)
    base_coaster = _cyl_y(0.165, 0.014, (0.0, 0.007, 0.0), (0.88, 0.78, 0.62), sections=12)
    if kind == "tomato":
        return _merge([
            base_coaster,
            _cyl_y(0.072, 0.022, (-0.06, 0.026, -0.04), col, sections=10),
            _cyl_y(0.040, 0.025, (-0.06, 0.027, -0.04), (0.98, 0.70, 0.45), sections=8),
            _cyl_y(0.072, 0.022, (0.06, 0.026, -0.02), col, sections=10),
            _cyl_y(0.040, 0.025, (0.06, 0.027, -0.02), (0.98, 0.70, 0.45), sections=8),
            _cyl_y(0.070, 0.022, (0.0, 0.036, 0.06), col, sections=10),
        ])
    if kind == "onion":
        return _merge([
            base_coaster,
            _cyl_y(0.074, 0.022, (-0.05, 0.026, -0.03), col, sections=10),
            _cyl_y(0.045, 0.026, (-0.05, 0.028, -0.03), (0.98, 0.97, 0.90), sections=10),
            _cyl_y(0.070, 0.022, (0.06, 0.026, 0.04), col, sections=10),
            _cyl_y(0.042, 0.026, (0.06, 0.028, 0.04), (0.98, 0.97, 0.90), sections=10),
        ])
    if kind == "carrot":
        return _merge([
            base_coaster,
            _cyl_y(0.048, 0.026, (-0.06, 0.028, -0.05), col, sections=10),
            _cyl_y(0.048, 0.026, (0.06, 0.028, -0.04), col, sections=10),
            _cyl_y(0.048, 0.026, (-0.05, 0.028, 0.05), col, sections=10),
            _box((0.14, 0.026, 0.036), (0.05, 0.030, 0.05), (1.0, 0.58, 0.14), rot=(0.0, 0.45, 0.0)),
        ])
    if kind == "mushroom":
        parts = [base_coaster]
        for ox, oz, yaw in [(-0.06, -0.04, 0.3), (0.06, -0.03, -0.4), (0.0, 0.06, 0.1)]:
            parts.append(_box((0.11, 0.026, 0.046), (ox, 0.032, oz - 0.015), col, rot=(0.0, yaw, 0.0)))
            parts.append(_box((0.040, 0.026, 0.055), (ox, 0.032, oz + 0.022), (0.92, 0.88, 0.80), rot=(0.0, yaw, 0.0)))
        return _merge(parts)
    if kind == "apple":
        parts = [base_coaster]
        for ox, oz, yaw in [(-0.06, -0.04, 0.5), (0.06, -0.03, -0.5), (-0.04, 0.06, -0.3), (0.06, 0.06, 0.4)]:
            parts.append(_box((0.095, 0.028, 0.042), (ox, 0.030, oz), (0.98, 0.94, 0.78), rot=(0.0, yaw, 0.0)))
            parts.append(_box((0.098, 0.024, 0.014), (ox, 0.032, oz + 0.018), col, rot=(0.0, yaw, 0.0)))
        return _merge(parts)
    if kind == "berry":
        return _merge([
            base_coaster,
            _sphere(0.046, (-0.06, 0.034, -0.04), col, scale=(1.0, 0.65, 1.0)),
            _sphere(0.046, (0.06, 0.034, -0.03), (0.68, 0.08, 0.38), scale=(1.0, 0.65, 1.0)),
            _sphere(0.046, (-0.04, 0.034, 0.06), (0.96, 0.20, 0.52), scale=(1.0, 0.65, 1.0)),
            _sphere(0.046, (0.06, 0.034, 0.05), col, scale=(1.0, 0.65, 1.0)),
        ])
    if kind == "fish":
        return _merge([
            base_coaster,
            _box((0.15, 0.032, 0.055), (-0.02, 0.032, -0.05), (0.35, 0.80, 0.98), rot=(0.0, 0.25, 0.0)),
            _box((0.15, 0.032, 0.055), (0.02, 0.032, 0.03), (0.62, 0.92, 1.0), rot=(0.0, -0.2, 0.0)),
            _box((0.11, 0.032, 0.045), (0.0, 0.052, 0.0), col, rot=(0.0, 0.6, 0.0)),
        ])
    # meat (cubes with marbling)
    return _merge([
        base_coaster,
        _box((0.085, 0.060, 0.085), (-0.06, 0.045, -0.05), col, rot=(0.0, 0.2, 0.0)),
        _box((0.085, 0.060, 0.085), (0.06, 0.045, -0.04), col, rot=(0.0, -0.3, 0.0)),
        _box((0.085, 0.060, 0.085), (-0.05, 0.045, 0.06), col, rot=(0.0, 0.5, 0.0)),
        _box((0.085, 0.060, 0.085), (0.06, 0.045, 0.05), (0.96, 0.86, 0.84), rot=(0.0, -0.1, 0.0)),
    ])


def _build_worked_mesh(token: str) -> tuple[np.ndarray, np.ndarray]:
    col = food_color(token)
    if token == "dough":
        return _sphere(0.145, (0.0, 0.055, 0.0), col, scale=(1.1, 0.52, 1.05))
    if token == "pastry_sheet":
        return _merge([
            _box((0.30, 0.026, 0.24), (0.0, 0.018, 0.0), (0.92, 0.78, 0.45)),
            _box((0.26, 0.030, 0.035), (0.0, 0.022, -0.10), (0.96, 0.85, 0.56)),
        ])
    if token == "double_pastry":
        return _merge([
            _box((0.30, 0.026, 0.24), (0.0, 0.016, 0.0), (0.86, 0.66, 0.30)),
            _box((0.28, 0.012, 0.22), (0.0, 0.034, 0.0), (0.62, 0.42, 0.16)),
            _box((0.30, 0.026, 0.24), (0.0, 0.052, 0.0), (0.94, 0.80, 0.44)),
        ])
    if token == "raw_pasta":
        return _box((0.24, 0.055, 0.19), (0.0, 0.030, 0.0), (0.94, 0.80, 0.30))
    if token == "fresh_pasta":
        return _merge([
            _box((0.26, 0.022, 0.036), (0.0, 0.014, -0.075), col),
            _box((0.26, 0.022, 0.036), (0.0, 0.014, -0.025), col),
            _box((0.26, 0.022, 0.036), (0.0, 0.014, 0.025), col),
            _box((0.26, 0.022, 0.036), (0.0, 0.014, 0.075), col),
        ])
    if token == "raw_tarte_tatin":
        return _merge([
            _cyl_y(0.185, 0.040, (0.0, 0.022, 0.0), (0.78, 0.36, 0.08), sections=14),
            _cyl_y(0.170, 0.026, (0.0, 0.052, 0.0), (0.94, 0.80, 0.46), sections=14),
        ])
    if token == "raw_mille_pastry":
        return _merge([
            _box((0.30, 0.028, 0.22), (0.0, 0.016, 0.0), (0.92, 0.78, 0.45)),
            _box((0.24, 0.016, 0.16), (0.0, 0.038, 0.0), (0.99, 0.88, 0.24)),
        ])
    if token == "lasagna_layer_1":
        return _merge([
            _box((0.30, 0.026, 0.24), (0.0, 0.016, 0.0), (0.98, 0.90, 0.42)),
            _box((0.27, 0.034, 0.21), (0.0, 0.044, 0.0), (0.62, 0.14, 0.10)),
        ])
    if token == "lasagna_sauce_mix":
        return _merge([
            _cyl_y(0.17, 0.045, (0.0, 0.024, 0.0), (0.96, 0.96, 0.98), sections=14),
            _box((0.11, 0.035, 0.18), (-0.055, 0.046, 0.0), (0.62, 0.14, 0.10)),
            _box((0.11, 0.035, 0.18), (0.055, 0.046, 0.0), (0.98, 0.96, 0.88)),
        ])
    if token == "raw_lasagna":
        return _merge([
            _box((0.30, 0.024, 0.24), (0.0, 0.014, 0.0), (0.98, 0.90, 0.42)),
            _box((0.28, 0.030, 0.22), (0.0, 0.040, 0.0), (0.62, 0.14, 0.10)),
            _box((0.28, 0.028, 0.22), (0.0, 0.068, 0.0), (0.98, 0.97, 0.92)),
        ])
    if token == "wellington_base":
        return _merge([
            _box((0.30, 0.026, 0.24), (0.0, 0.015, 0.0), (0.92, 0.78, 0.45)),
            _box((0.22, 0.026, 0.16), (0.0, 0.038, 0.0), (0.34, 0.20, 0.12)),
        ])
    if token == "meat_duxelles":
        return _merge([
            _box((0.24, 0.085, 0.16), (0.0, 0.045, 0.0), (0.58, 0.16, 0.12)),
            _box((0.20, 0.032, 0.17), (0.0, 0.095, 0.0), (0.32, 0.20, 0.12)),
        ])
    if token == "wellington_rolled":
        return _merge([
            _cyl_y(0.105, 0.26, (0.0, 0.105, 0.0), (0.90, 0.75, 0.44), rot=(np.pi / 2.0, 0.0, 0.3), sections=14),
            _cyl_y(0.085, 0.27, (0.0, 0.105, 0.0), (0.34, 0.20, 0.12), rot=(np.pi / 2.0, 0.0, 0.3), sections=12),
            _cyl_y(0.058, 0.28, (0.0, 0.105, 0.0), (0.72, 0.16, 0.14), rot=(np.pi / 2.0, 0.0, 0.3), sections=12),
        ])
    if token == "raw_wellington":
        return _merge([
            _cyl_y(0.112, 0.27, (0.0, 0.110, 0.0), (0.95, 0.72, 0.18), rot=(np.pi / 2.0, 0.0, 0.3), sections=14),
            _box((0.22, 0.024, 0.030), (-0.02, 0.215, -0.02), (0.76, 0.42, 0.08), rot=(0.0, 0.3, 0.0)),
            _box((0.22, 0.024, 0.030), (0.02, 0.215, 0.02), (0.76, 0.42, 0.08), rot=(0.0, -0.5, 0.0)),
        ])
    if token == "surf_turf_mix":
        return _merge([
            _cyl_y(0.175, 0.040, (0.0, 0.022, 0.0), (0.96, 0.96, 0.98), sections=14),
            _box((0.11, 0.040, 0.18), (-0.055, 0.045, 0.0), (0.32, 0.72, 0.92)),
            _box((0.11, 0.040, 0.18), (0.055, 0.045, 0.0), (0.50, 0.14, 0.14)),
        ])
    if token == "pie_layer_1":
        return _merge([
            _cyl_y(0.185, 0.048, (0.0, 0.026, 0.0), (0.88, 0.70, 0.34), sections=14),
            _cyl_y(0.155, 0.030, (0.0, 0.058, 0.0), (0.32, 0.74, 0.94), sections=14),
        ])
    if token == "pie_filled":
        return _merge([
            _cyl_y(0.185, 0.048, (0.0, 0.026, 0.0), (0.88, 0.70, 0.34), sections=14),
            _cyl_y(0.160, 0.030, (0.0, 0.058, 0.0), (0.32, 0.74, 0.94), sections=14),
            _sphere(0.135, (0.0, 0.085, 0.0), (0.52, 0.14, 0.14), scale=(1.0, 0.45, 1.0)),
        ])
    if token == "raw_surf_turf_pie":
        return _merge([
            _cyl_y(0.185, 0.055, (0.0, 0.030, 0.0), (0.88, 0.70, 0.34), sections=14),
            _sphere(0.178, (0.0, 0.068, 0.0), (0.95, 0.72, 0.18), scale=(1.0, 0.38, 1.0)),
            _box((0.22, 0.022, 0.032), (0.0, 0.132, 0.0), (0.99, 0.88, 0.26)),
            _box((0.032, 0.022, 0.22), (0.0, 0.132, 0.0), (0.99, 0.88, 0.26)),
        ])
    return _merge([
        _box((0.26, 0.055, 0.20), (0.0, 0.028, 0.0), (0.90, 0.76, 0.45)),
        _box((0.22, 0.055, 0.16), (0.0, 0.075, 0.0), col),
    ])


def _build_cooked_mesh(token: str) -> tuple[np.ndarray, np.ndarray]:
    col = food_color(token)
    if token == "soft_egg":
        return _merge([
            _sphere(0.095, (0.0, 0.045, 0.0), (0.98, 0.98, 0.95), scale=(1.2, 0.55, 0.95)),
            _sphere(0.055, (0.0, 0.085, 0.0), (0.98, 0.68, 0.08), scale=(1.0, 0.65, 1.0)),
        ])
    if token == "seared_meat":
        return _merge([
            _box((0.24, 0.075, 0.16), (0.0, 0.040, 0.0), col),
            _box((0.032, 0.082, 0.168), (-0.05, 0.042, 0.0), (0.24, 0.08, 0.04), rot=(0.0, 0.2, 0.0)),
            _box((0.032, 0.082, 0.168), (0.05, 0.042, 0.0), (0.24, 0.08, 0.04), rot=(0.0, 0.2, 0.0)),
        ])
    if token == "seared_fish":
        return _merge([
            _box((0.26, 0.055, 0.13), (0.0, 0.030, 0.0), col),
            _box((0.030, 0.062, 0.136), (-0.05, 0.032, 0.0), (0.08, 0.48, 0.78), rot=(0.0, 0.25, 0.0)),
            _box((0.030, 0.062, 0.136), (0.05, 0.032, 0.0), (0.08, 0.48, 0.78), rot=(0.0, 0.25, 0.0)),
        ])
    if token == "sauteed_carrot":
        return _merge([
            _cyl_y(0.15, 0.025, (0.0, 0.014, 0.0), (0.96, 0.96, 0.98), sections=14),
            _box((0.15, 0.032, 0.038), (-0.02, 0.034, -0.04), col, rot=(0.0, 0.3, 0.0)),
            _box((0.15, 0.032, 0.038), (0.02, 0.034, 0.04), (1.0, 0.65, 0.14), rot=(0.0, -0.4, 0.0)),
        ])
    if token == "seared_surf_turf":
        return _merge([
            _box((0.12, 0.060, 0.15), (-0.065, 0.032, 0.0), (0.50, 0.16, 0.12)),
            _box((0.12, 0.055, 0.15), (0.065, 0.030, 0.0), (0.45, 0.78, 0.94)),
        ])
    if token == "baked_bread":
        return _merge([
            _sphere(0.13, (0.0, 0.068, 0.0), col, scale=(1.35, 0.72, 0.85)),
            _box((0.04, 0.04, 0.14), (-0.05, 0.115, 0.0), (0.95, 0.82, 0.56), rot=(0.0, 0.3, 0.0)),
            _box((0.04, 0.04, 0.14), (0.05, 0.115, 0.0), (0.95, 0.82, 0.56), rot=(0.0, 0.3, 0.0)),
        ])
    if token == "baked_tart_shell":
        return _merge([
            _cyl_y(0.19, 0.065, (0.0, 0.034, 0.0), col, sections=16),
            _cyl_y(0.145, 0.045, (0.0, 0.052, 0.0), (0.56, 0.36, 0.12), sections=16),
        ])
    if token in ("baked_mille_pastry", "baked_tarte_tatin", "baked_lasagna", "baked_wellington", "baked_surf_turf_pie"):
        if token == "baked_wellington":
            return _merge([
                _cyl_y(0.115, 0.27, (0.0, 0.110, 0.0), col, rot=(np.pi / 2.0, 0.0, 0.3), sections=14),
                _box((0.23, 0.024, 0.030), (-0.02, 0.215, -0.02), (0.55, 0.28, 0.06), rot=(0.0, 0.3, 0.0)),
                _box((0.23, 0.024, 0.030), (0.02, 0.215, 0.02), (0.55, 0.28, 0.06), rot=(0.0, -0.5, 0.0)),
            ])
        if token == "baked_lasagna":
            return _merge([
                _box((0.32, 0.075, 0.26), (0.0, 0.040, 0.0), (0.94, 0.96, 0.98)),
                _box((0.28, 0.055, 0.22), (0.0, 0.065, 0.0), col),
                _sphere(0.032, (0.0, 0.105, 0.0), (0.12, 0.65, 0.22)),
            ])
        return _merge([
            _cyl_y(0.185, 0.065, (0.0, 0.034, 0.0), col, sections=16),
            _sphere(0.145, (0.0, 0.070, 0.0), (0.94, 0.64, 0.18), scale=(1.0, 0.42, 1.0)),
        ])
    return _merge([
        _cyl_y(0.16, 0.060, (0.0, 0.030, 0.0), (0.96, 0.96, 0.98), sections=14),
        _sphere(0.13, (0.0, 0.066, 0.0), col, scale=(1.05, 0.42, 1.05)),
    ])


def _build_burnt_mesh() -> tuple[np.ndarray, np.ndarray]:
    return _merge([
        _sphere(0.125, (0.0, 0.055, 0.0), (0.10, 0.10, 0.12), scale=(1.1, 0.55, 0.95)),
        _box((0.12, 0.07, 0.10), (-0.04, 0.065, 0.02), (0.07, 0.07, 0.08), rot=(0.2, 0.5, 0.1)),
        _box((0.09, 0.06, 0.11), (0.05, 0.06, -0.03), (0.16, 0.15, 0.17), rot=(-0.2, 0.8, 0.0)),
    ])


@lru_cache(maxsize=1)
def get_mesh_library() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build and cache every static, cookware, dish, and ingredient mesh for the 3D baker."""
    lib: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # 1. Static kitchen background (room + 18 stations merged into 1 single mesh)
    station_files = {
        "counter": "station_counter.glb",
        "chop": "station_chop.glb",
        "fridge": "station_fridge.glb",
        "veggies": "station_veggies.glb",
        "fruits": "station_fruits.glb",
        "pantry": "station_pantry.glb",
        "cookware": "station_cookware.glb",
        "stove": "station_stove.glb",
        "oven": "station_oven.glb",
        "sink": "station_sink.glb",
        "plates": "station_plates.glb",
        "trash": "station_trash.glb",
        "serve": "station_serve.glb",
    }
    loaded_st = {k: load_glb_tris(MODELS_DIR / "kitchen" / fn) for k, fn in station_files.items()}
    sk_tris: list[np.ndarray] = []
    sk_cols: list[np.ndarray] = []
    room_t, room_c = load_glb_tris(MODELS_DIR / "kitchen" / "kitchen_room.glb")
    sk_tris.append(room_t)
    sk_cols.append(room_c)
    for st in KITCHEN_STATIONS:
        t, c = loaded_st[st.kind]
        yaw = float(np.arctan2(st.facing_x, st.facing_z))
        sk_tris.append(transform_tris_yaw(t, st.x, 0.0, st.z, yaw))
        sk_cols.append(c)
    lib["static_kitchen"] = (
        np.concatenate(sk_tris, axis=0).astype(np.float32),
        np.concatenate(sk_cols, axis=0).astype(np.float32),
    )

    # 2. Chef
    lib["chef"] = load_glb_tris(MODELS_DIR / "characters" / "chef_player.glb")

    # 3. All .glb dishes under dishes/
    for glb in sorted((MODELS_DIR / "dishes").glob("*.glb")):
        lib[glb.stem] = load_glb_tris(glb)

    # 4. Cookware, lids, oven shutter, plates
    lib.update(_build_cookware_and_plates())

    # 5. All known ingredients & prep states
    for kind in ("meat", "fish", "tomato", "onion", "carrot", "mushroom", "apple", "berry", "lemon", "flour", "rice", "milk", "egg", "water"):
        lib[f"food_raw_{kind}"] = _build_raw_food_mesh(kind, washed=False)
        lib[f"food_washed_{kind}"] = _build_raw_food_mesh(kind, washed=True)
        lib[f"food_chopped_{kind}"] = _build_chopped_mesh(kind)

    lib["food_burnt"] = _build_burnt_mesh()
    return lib


def resolve_food_mesh_key(token: str, prep: str | None = None, washed: bool = False) -> str:
    """Return cached mesh key in `get_mesh_library()` for a food item / vessel content token."""
    lib = get_mesh_library()
    if prep == "burnt" or "burnt" in token:
        return "food_burnt"

    if prep == "chopped" or token.startswith("chopped_"):
        base = token.removeprefix("chopped_")
        key = f"food_chopped_{base}"
        if key not in lib:
            lib[key] = _build_chopped_mesh(base)
        return key

    base_clean = token.removeprefix("washed_")
    if washed or token.startswith("washed_"):
        key = f"food_washed_{base_clean}"
        if key not in lib:
            lib[key] = _build_raw_food_mesh(base_clean, washed=True)
        return key

    raw_key = f"food_raw_{token}"
    if raw_key in lib:
        return raw_key

    # Worked dough / assembly vs cooked sauces / bakes
    worked_tokens = {
        "dough",
        "pastry_sheet",
        "double_pastry",
        "raw_pasta",
        "fresh_pasta",
        "raw_tarte_tatin",
        "raw_mille_pastry",
        "lasagna_layer_1",
        "lasagna_sauce_mix",
        "raw_lasagna",
        "wellington_base",
        "wellington_rolled",
        "meat_duxelles",
        "raw_wellington",
        "pie_layer_1",
        "pie_filled",
        "surf_turf_mix",
        "raw_surf_turf_pie",
    }
    if prep == "worked" or token in worked_tokens or token.startswith("raw_"):
        key = f"food_worked_{token}"
        if key not in lib:
            lib[key] = _build_worked_mesh(token)
        return key

    key = f"food_cooked_{token}"
    if key not in lib:
        lib[key] = _build_cooked_mesh(token)
    return key
