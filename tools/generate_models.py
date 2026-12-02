"""Procedural stylized low-poly PBR .glb generator for ChefBench 3D.

Coordinate system: Right-handed Y-up (+Y up, 1 unit = 1 meter).
All character models face -Z forward convention.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import trimesh
from trimesh.transformations import euler_matrix, rotation_matrix, translation_matrix
from trimesh.visual.material import PBRMaterial

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "chefbench" / "assets" / "models"


def hex_to_rgba(color: str | Iterable[int], alpha: int = 255) -> list[int]:
    """Convert a hex color string or RGB/RGBA tuple into [R, G, B, A] ints (0-255)."""
    if isinstance(color, str):
        c = color.lstrip("#")
        if len(c) == 6:
            return [int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), alpha]
        if len(c) == 8:
            return [int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), int(c[6:8], 16)]
        raise ValueError(f"Invalid hex color: {color}")
    vals = list(color)
    if len(vals) == 3:
        return [int(vals[0]), int(vals[1]), int(vals[2]), alpha]
    return [int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3])]


def pbr(color: str | Iterable[int], roughness: float = 0.6, metallic: float = 0.0) -> PBRMaterial:
    """Create a glTF PBR material with flat solid color."""
    return PBRMaterial(
        baseColorFactor=hex_to_rgba(color),
        roughnessFactor=float(roughness),
        metallicFactor=float(metallic),
    )


def apply_transform(
    mesh: trimesh.Trimesh,
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> trimesh.Trimesh:
    """Scale, rotate (Euler XYZ in radians), and translate a mesh in place."""
    if scale != (1.0, 1.0, 1.0):
        s_mat = np.diag([scale[0], scale[1], scale[2], 1.0])
        mesh.apply_transform(s_mat)
    if rot != (0.0, 0.0, 0.0):
        r_mat = euler_matrix(rot[0], rot[1], rot[2], "sxyz")
        mesh.apply_transform(r_mat)
    if pos != (0.0, 0.0, 0.0):
        mesh.apply_transform(translation_matrix(pos))
    return mesh


def with_material(mesh: trimesh.Trimesh, mat: PBRMaterial) -> trimesh.Trimesh:
    """Assign a PBRMaterial via TextureVisuals so glTF export preserves baseColorFactor."""
    mesh.visual = trimesh.visual.TextureVisuals(material=mat)
    return mesh


def box_part(
    size: tuple[float, float, float],
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    mat: PBRMaterial | None = None,
) -> trimesh.Trimesh:
    """Create an oriented box centered at `pos`."""
    m = trimesh.creation.box(extents=size)
    apply_transform(m, pos=pos, rot=rot)
    if mat is not None:
        with_material(m, mat)
    return m


def cyl_y(
    radius: float,
    height: float,
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    sections: int = 20,
    mat: PBRMaterial | None = None,
) -> trimesh.Trimesh:
    """Create a cylinder aligned along +Y (rotating trimesh's Z-aligned default)."""
    m = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    m.apply_transform(rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0]))
    apply_transform(m, pos=pos, rot=rot)
    if mat is not None:
        with_material(m, mat)
    return m


def capsule_y(
    radius: float,
    height: float,
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    sections: int = 16,
    mat: PBRMaterial | None = None,
) -> trimesh.Trimesh:
    """Create a capsule aligned along +Y (rotating trimesh's Z-aligned default)."""
    m = trimesh.creation.capsule(radius=radius, height=height, count=[sections, sections // 2])
    m.apply_transform(rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0]))
    apply_transform(m, pos=pos, rot=rot)
    if mat is not None:
        with_material(m, mat)
    return m


def sphere_part(
    radius: float,
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    subdivisions: int = 2,
    mat: PBRMaterial | None = None,
) -> trimesh.Trimesh:
    """Create an icosphere (optionally ellipsoid-scaled) at `pos`."""
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    apply_transform(m, pos=pos, rot=rot, scale=scale)
    if mat is not None:
        with_material(m, mat)
    return m


def export_scene(parts: dict[str, trimesh.Trimesh], out_path: Path) -> None:
    """Export named mesh parts into a clean .glb file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    for name, mesh in parts.items():
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    data = scene.export(file_type="glb")
    out_path.write_bytes(data)


# ---------------------------------------------------------------------------
# Shared Materials
# ---------------------------------------------------------------------------
MAT_WHITE_CLOTH = pbr("#F8FAFC", roughness=0.75)
MAT_SKIN = pbr("#F7C59F", roughness=0.65)
MAT_CHEEK = pbr("#F48FB1", roughness=0.70)
MAT_DARK_EYE = pbr("#1E293B", roughness=0.25)
MAT_SHOE = pbr("#1F2937", roughness=0.55)
MAT_MUSTACHE = pbr("#4B2E1E", roughness=0.75)
MAT_BUTTON = pbr("#334155", roughness=0.35, metallic=0.2)

MAT_WOOD_WARM = pbr("#B87A4B", roughness=0.68)
MAT_WOOD_DARK = pbr("#6F4529", roughness=0.72)
MAT_PLINTH = pbr("#292524", roughness=0.80)
MAT_BUTCHER_TOP = pbr("#F5E6D3", roughness=0.52)
MAT_BRASS = pbr("#D99B26", roughness=0.30, metallic=0.78)
MAT_STEEL = pbr("#CBD5E1", roughness=0.28, metallic=0.68)
MAT_STEEL_DARK = pbr("#475569", roughness=0.38, metallic=0.55)
MAT_SLATE = pbr("#475569", roughness=0.58)
MAT_CHARCOAL = pbr("#334155", roughness=0.55, metallic=0.25)
MAT_IRON = pbr("#1E293B", roughness=0.45, metallic=0.60)
MAT_BURNER_GLOW = pbr("#F97316", roughness=0.30)
MAT_CERAMIC_WHITE = pbr("#FFFFFF", roughness=0.22)
MAT_CERAMIC_RIM = pbr("#3B82F6", roughness=0.28)
MAT_CRATE_WOOD = pbr("#C68B59", roughness=0.75)
MAT_CRATE_TRIM = pbr("#8C5832", roughness=0.78)
MAT_CRATE_INNER = pbr("#5C3A21", roughness=0.85)


# ---------------------------------------------------------------------------
# A. Characters (All facing -Z, standing on y = 0.0, height ~1.35m)
# ---------------------------------------------------------------------------
def build_chef_character(
    apron_color: str,
    hat_style: str,
    accent_color: str | None = None,
    has_mustache: bool = True,
) -> dict[str, trimesh.Trimesh]:
    """Build a stylized Overcooked-inspired chibi chef standing on y=0 facing -Z."""
    mat_apron = pbr(apron_color, roughness=0.65)
    parts: dict[str, trimesh.Trimesh] = {}

    # Shoes & short legs resting cleanly at y = 0.0..0.18
    for side, sx in [("L", -0.105), ("R", 0.105)]:
        parts[f"Foot{side}"] = sphere_part(
            0.08, pos=(sx, 0.06, -0.02), scale=(0.95, 0.75, 1.35), subdivisions=1, mat=MAT_SHOE
        )
        parts[f"Leg{side}"] = cyl_y(0.055, 0.11, pos=(sx, 0.145, 0.0), sections=12, mat=MAT_CHARCOAL)

    # Chunky rounded chef jacket torso (y = 0.18..0.66)
    parts["Torso"] = cyl_y(0.23, 0.44, pos=(0.0, 0.42, 0.0), sections=16, mat=MAT_WHITE_CLOTH)
    parts["ShoulderCap"] = sphere_part(
        0.23, pos=(0.0, 0.62, 0.0), scale=(1.02, 0.42, 0.96), subdivisions=1, mat=MAT_WHITE_CLOTH
    )
    parts["WaistHem"] = sphere_part(
        0.235, pos=(0.0, 0.22, 0.0), scale=(1.0, 0.35, 0.96), subdivisions=1, mat=MAT_WHITE_CLOTH
    )

    # Colored Apron covering front (-Z) and wrapping lower waist
    parts["ApronSkirt"] = cyl_y(
        0.242, 0.22, pos=(0.0, 0.30, -0.01), sections=16, mat=mat_apron
    )
    parts["ApronBib"] = box_part(
        (0.24, 0.24, 0.06), pos=(0.0, 0.50, -0.215), mat=mat_apron
    )
    parts["ApronPocket"] = box_part(
        (0.14, 0.09, 0.025), pos=(0.0, 0.31, -0.25), mat=mat_apron
    )

    # Jacket buttons (on -Z upper chest if visible) or collar
    parts["Collar"] = cyl_y(0.14, 0.06, pos=(0.0, 0.66, 0.0), sections=14, mat=MAT_WHITE_CLOTH)
    if accent_color:
        mat_acc = pbr(accent_color, roughness=0.55)
        parts["Neckerchief"] = cyl_y(0.155, 0.055, pos=(0.0, 0.65, -0.01), sections=14, mat=mat_acc)
        parts["NeckerchiefKnot"] = sphere_part(0.045, pos=(0.0, 0.63, -0.155), subdivisions=1, mat=mat_acc)
    else:
        parts["ButtonL"] = sphere_part(0.018, pos=(-0.06, 0.59, -0.225), subdivisions=1, mat=MAT_BUTTON)
        parts["ButtonR"] = sphere_part(0.018, pos=(0.06, 0.59, -0.225), subdivisions=1, mat=MAT_BUTTON)

    # Rounded arms & hands angled forward toward -Z ready to carry dishes
    for side, sx in [("L", -0.265), ("R", 0.265)]:
        rot_z = -0.28 if side == "L" else 0.28
        parts[f"Arm{side}"] = capsule_y(
            0.062, 0.18, pos=(sx, 0.49, -0.07), rot=(-0.55, 0.0, rot_z), sections=10, mat=MAT_WHITE_CLOTH
        )
        parts[f"Hand{side}"] = sphere_part(
            0.064, pos=(sx * 0.98, 0.41, -0.20), subdivisions=1, mat=MAT_SKIN
        )

    # Big cute head (radius 0.225 at y = 0.86)
    parts["Head"] = sphere_part(
        0.225, pos=(0.0, 0.86, 0.0), scale=(1.04, 0.96, 1.0), subdivisions=2, mat=MAT_SKIN
    )
    parts["EarL"] = sphere_part(0.045, pos=(-0.225, 0.85, 0.01), subdivisions=1, mat=MAT_SKIN)
    parts["EarR"] = sphere_part(0.045, pos=(0.225, 0.85, 0.01), subdivisions=1, mat=MAT_SKIN)

    # Facial features on -Z side
    parts["EyeL"] = sphere_part(0.028, pos=(-0.082, 0.88, -0.205), scale=(0.85, 1.25, 0.6), subdivisions=1, mat=MAT_DARK_EYE)
    parts["EyeR"] = sphere_part(0.028, pos=(0.082, 0.88, -0.205), scale=(0.85, 1.25, 0.6), subdivisions=1, mat=MAT_DARK_EYE)
    parts["CheekL"] = sphere_part(0.036, pos=(-0.135, 0.82, -0.175), scale=(1.1, 0.7, 0.5), subdivisions=1, mat=MAT_CHEEK)
    parts["CheekR"] = sphere_part(0.036, pos=(0.135, 0.82, -0.175), scale=(1.1, 0.7, 0.5), subdivisions=1, mat=MAT_CHEEK)
    parts["Nose"] = sphere_part(0.034, pos=(0.0, 0.84, -0.225), scale=(1.15, 0.9, 1.0), subdivisions=1, mat=MAT_SKIN)

    if has_mustache:
        parts["MustacheL"] = sphere_part(
            0.038, pos=(-0.042, 0.795, -0.215), rot=(0.0, 0.0, 0.25), scale=(1.55, 0.65, 0.65), subdivisions=1, mat=MAT_MUSTACHE
        )
        parts["MustacheR"] = sphere_part(
            0.038, pos=(0.042, 0.795, -0.215), rot=(0.0, 0.0, -0.25), scale=(1.55, 0.65, 0.65), subdivisions=1, mat=MAT_MUSTACHE
        )

    # Hat styles
    if hat_style == "toque":
        parts["HatBand"] = cyl_y(0.205, 0.13, pos=(0.0, 1.05, 0.01), sections=16, mat=MAT_WHITE_CLOTH)
        parts["HatPuffCenter"] = sphere_part(
            0.22, pos=(0.0, 1.21, 0.01), scale=(1.08, 0.82, 1.08), subdivisions=1, mat=MAT_WHITE_CLOTH
        )
        for idx, (ox, oz) in enumerate([(-0.11, -0.07), (0.11, -0.07), (-0.11, 0.09), (0.11, 0.09)]):
            parts[f"HatPuff{idx}"] = sphere_part(
                0.13, pos=(ox, 1.21, oz), scale=(1.0, 0.85, 1.0), subdivisions=1, mat=MAT_WHITE_CLOTH
            )
    elif hat_style == "beret":
        mat_hat = pbr(apron_color, roughness=0.65)
        parts["HatBand"] = cyl_y(0.205, 0.07, pos=(0.0, 1.04, 0.01), sections=16, mat=mat_hat)
        parts["HatBeret"] = sphere_part(
            0.24, pos=(0.0, 1.12, 0.03), rot=(0.15, 0.0, 0.0), scale=(1.1, 0.45, 1.1), subdivisions=1, mat=mat_hat
        )
        parts["SignalGem"] = sphere_part(
            0.055, pos=(0.0, 1.24, 0.02), subdivisions=1, mat=pbr("#22D3EE", roughness=0.20)
        )
    elif hat_style == "visor_cap":
        mat_hat = pbr(apron_color, roughness=0.62)
        parts["HatCapCrown"] = sphere_part(
            0.22, pos=(0.0, 1.02, 0.01), scale=(1.02, 0.72, 1.04), subdivisions=1, mat=mat_hat
        )
        parts["HatVisor"] = box_part(
            (0.26, 0.03, 0.15), pos=(0.0, 1.00, -0.22), rot=(0.12, 0.0, 0.0), mat=MAT_CHARCOAL
        )
        parts["SignalGem"] = sphere_part(
            0.055, pos=(0.0, 1.19, 0.01), subdivisions=1, mat=pbr("#38BDF8", roughness=0.20)
        )

    return parts


# ---------------------------------------------------------------------------
# B. Kitchen Room & Modular Stations
# ---------------------------------------------------------------------------
def build_kitchen_room() -> dict[str, trimesh.Trimesh]:
    """Build hyper-compact 6x5 tiled floor (y=0) + 3 diorama walls (open front +Z)."""
    parts: dict[str, trimesh.Trimesh] = {}

    mat_tile_a = pbr("#F5EBD9", roughness=0.72)
    mat_tile_b = pbr("#E4CFB2", roughness=0.72)
    mat_grout = pbr("#9A846A", roughness=0.90)

    # Solid subfloor grout bed
    parts["Subfloor"] = box_part((6.4, 0.14, 5.4), pos=(0.0, -0.09, 0.0), mat=mat_grout)

    # 6x5 floor tiles (c=0..5 -> x=c-2.5, r=0..4 -> z=r-2.0)
    for r in range(5):
        for c in range(6):
            x = float(c) - 2.5
            z = float(r) - 2.0
            mat = mat_tile_a if (r + c) % 2 == 0 else mat_tile_b
            parts[f"Tile_{c}_{r}"] = box_part((0.97, 0.04, 0.97), pos=(x, -0.02, z), mat=mat)

    # Diorama walls: Back (z=-2.64), Left (x=-3.14), Right (x=+3.14). Front (+Z) kept open!
    mat_wall_upper = pbr("#FBF5EA", roughness=0.78)
    mat_wall_wainscot = pbr("#A46B3E", roughness=0.70)
    mat_wall_trim = pbr("#5C3A21", roughness=0.65)
    mat_window_frame = pbr("#7C4D2B", roughness=0.62)
    mat_window_glass = pbr("#BAE6FD", roughness=0.15, metallic=0.1)

    wall_h = 1.75
    # Back wall
    parts["WallBackUpper"] = box_part((6.56, wall_h - 0.65, 0.24), pos=(0.0, 1.20, -2.64), mat=mat_wall_upper)
    parts["WallBackWainscot"] = box_part((6.56, 0.65, 0.26), pos=(0.0, 0.325, -2.64), mat=mat_wall_wainscot)
    parts["WallBackTrim"] = box_part((6.62, 0.09, 0.30), pos=(0.0, wall_h + 0.04, -2.64), mat=mat_wall_trim)

    # Cozy wide framed window on right-center of back wall (clear of tall fridge at x=-1.5)
    parts["WindowFrame0"] = box_part((2.10, 0.60, 0.08), pos=(1.0, 1.30, -2.51), mat=mat_window_frame)
    parts["WindowGlass0"] = box_part((1.90, 0.44, 0.09), pos=(1.0, 1.30, -2.50), mat=mat_window_glass)
    parts["WindowMullion0"] = box_part((0.06, 0.44, 0.10), pos=(1.0, 1.30, -2.495), mat=mat_window_frame)

    # Left & Right walls
    for side, wx in [("Left", -3.14), ("Right", 3.14)]:
        parts[f"Wall{side}Upper"] = box_part((0.24, wall_h - 0.65, 5.28), pos=(wx, 1.20, -0.02), mat=mat_wall_upper)
        parts[f"Wall{side}Wainscot"] = box_part((0.26, 0.65, 5.28), pos=(wx, 0.325, -0.02), mat=mat_wall_wainscot)
        parts[f"Wall{side}Trim"] = box_part((0.30, 0.09, 5.34), pos=(wx, wall_h + 0.04, -0.02), mat=mat_wall_trim)

    # Subtle front floor edge lip
    parts["FrontEdgeTrim"] = box_part((6.56, 0.06, 0.14), pos=(0.0, 0.01, 2.57), mat=mat_wall_trim)

    return parts


def _base_counter_parts(
    cabinet_mat: PBRMaterial = MAT_WOOD_WARM,
    top_mat: PBRMaterial = MAT_BUTCHER_TOP,
    include_door: bool = True,
) -> dict[str, trimesh.Trimesh]:
    """Standard 0.96x0.90x0.96 kitchen cabinet + top slab resting on y=0.0."""
    parts: dict[str, trimesh.Trimesh] = {
        "Plinth": box_part((0.90, 0.08, 0.90), pos=(0.0, 0.04, 0.0), mat=MAT_PLINTH),
        "Cabinet": box_part((0.94, 0.72, 0.94), pos=(0.0, 0.44, 0.0), mat=cabinet_mat),
        "TopSlab": box_part((0.98, 0.10, 0.98), pos=(0.0, 0.85, 0.0), mat=top_mat),
    }
    if include_door:
        parts["FrontDoor"] = box_part((0.72, 0.52, 0.04), pos=(0.0, 0.44, 0.475), mat=MAT_WOOD_DARK)
        parts["FrontHandle"] = box_part((0.18, 0.035, 0.04), pos=(0.0, 0.60, 0.505), mat=MAT_BRASS)
    return parts


def build_station_counter() -> dict[str, trimesh.Trimesh]:
    return _base_counter_parts()


def build_station_chop() -> dict[str, trimesh.Trimesh]:
    parts = _base_counter_parts()
    mat_board = pbr("#DEB887", roughness=0.60)
    parts["ChopBoard"] = box_part((0.68, 0.05, 0.52), pos=(0.0, 0.925, 0.02), mat=mat_board)
    parts["KnifeBlade"] = box_part((0.26, 0.015, 0.09), pos=(0.06, 0.96, 0.04), rot=(0.0, 0.35, 0.0), mat=MAT_STEEL)
    parts["KnifeHandle"] = box_part((0.13, 0.025, 0.032), pos=(-0.11, 0.962, 0.10), rot=(0.0, 0.35, 0.0), mat=MAT_WOOD_DARK)
    return parts


def build_station_fridge() -> dict[str, trimesh.Trimesh]:
    """Chilled Meat & Fish Refrigerator (1.62m tall) with visible chilled shelves."""
    mat_fridge = pbr("#E0F2FE", roughness=0.35, metallic=0.10)
    mat_cap = pbr("#7DD3FC", roughness=0.32, metallic=0.15)
    mat_door = pbr("#F0F9FF", roughness=0.30, metallic=0.10)
    mat_recess = pbr("#0F2942", roughness=0.65)
    mat_shelf = pbr("#BAE6FD", roughness=0.20)
    mat_steak = pbr("#DC2626", roughness=0.48)
    mat_fat = pbr("#FECACA", roughness=0.52)
    mat_fish = pbr("#38BDF8", roughness=0.28, metallic=0.30)

    parts = {
        "Plinth": box_part((0.88, 0.08, 0.88), pos=(0.0, 0.04, 0.0), mat=MAT_PLINTH),
        "FridgeBack": box_part((0.92, 1.48, 0.68), pos=(0.0, 0.82, -0.10), mat=mat_fridge),
        "FridgeLower": box_part((0.92, 0.58, 0.24), pos=(0.0, 0.37, 0.34), mat=mat_fridge),
        "FreezerDoor": box_part((0.84, 0.48, 0.05), pos=(0.0, 0.37, 0.465), mat=mat_door),
        "FreezerHandle": box_part((0.46, 0.035, 0.04), pos=(0.0, 0.54, 0.505), mat=MAT_STEEL),
        # Upper chilled display niche
        "DisplayBack": box_part((0.76, 0.80, 0.06), pos=(0.0, 1.12, 0.23), mat=mat_recess),
        "FrameL": box_part((0.08, 0.84, 0.22), pos=(-0.42, 1.12, 0.35), mat=mat_fridge),
        "FrameR": box_part((0.08, 0.84, 0.22), pos=(0.42, 1.12, 0.35), mat=mat_fridge),
        "FrameTop": box_part((0.94, 0.08, 0.92), pos=(0.0, 1.58, -0.01), mat=mat_cap),
        "DisplayHandle": box_part((0.035, 0.44, 0.045), pos=(0.40, 1.14, 0.485), mat=MAT_STEEL),
        "ShelfBot": box_part((0.76, 0.03, 0.20), pos=(0.0, 0.80, 0.35), mat=mat_shelf),
        "ShelfMid": box_part((0.76, 0.03, 0.20), pos=(0.0, 1.14, 0.35), mat=mat_shelf),
        # Meats on lower shelf
        "Steak1": box_part((0.26, 0.08, 0.16), pos=(-0.18, 0.86, 0.35), rot=(0.0, 0.2, 0.0), mat=mat_steak),
        "Marble1": box_part((0.18, 0.085, 0.04), pos=(-0.18, 0.865, 0.35), rot=(0.0, 0.2, 0.0), mat=mat_fat),
        "Steak2": box_part((0.26, 0.08, 0.16), pos=(0.16, 0.86, 0.35), rot=(0.0, -0.2, 0.0), mat=mat_steak),
        "Marble2": box_part((0.18, 0.085, 0.04), pos=(0.16, 0.865, 0.35), rot=(0.0, -0.2, 0.0), mat=mat_fat),
        # Fish on upper shelf
        "Fish1Body": sphere_part(0.11, pos=(-0.16, 1.22, 0.35), scale=(1.35, 0.55, 0.72), mat=mat_fish),
        "Fish1Tail": box_part((0.08, 0.09, 0.03), pos=(-0.31, 1.22, 0.35), rot=(0.0, 0.0, 0.78), mat=mat_fish),
        "Fish2Body": sphere_part(0.11, pos=(0.17, 1.22, 0.35), scale=(1.35, 0.55, 0.72), mat=mat_fish),
        "Fish2Tail": box_part((0.08, 0.09, 0.03), pos=(0.02, 1.22, 0.35), rot=(0.0, 0.0, 0.78), mat=mat_fish),
    }
    return parts


def _produce_crate_base() -> dict[str, trimesh.Trimesh]:
    return {
        "Plinth": box_part((0.90, 0.08, 0.90), pos=(0.0, 0.04, 0.0), mat=MAT_PLINTH),
        "CrateBody": box_part((0.94, 0.68, 0.94), pos=(0.0, 0.42, 0.0), mat=MAT_CRATE_WOOD),
        "CrateBed": box_part((0.80, 0.06, 0.80), pos=(0.0, 0.77, 0.0), mat=MAT_CRATE_INNER),
        "RimN": box_part((0.96, 0.11, 0.09), pos=(0.0, 0.815, -0.435), mat=MAT_CRATE_TRIM),
        "RimS": box_part((0.96, 0.11, 0.09), pos=(0.0, 0.815, 0.435), mat=MAT_CRATE_TRIM),
        "RimW": box_part((0.09, 0.11, 0.80), pos=(-0.435, 0.815, 0.0), mat=MAT_CRATE_TRIM),
        "RimE": box_part((0.09, 0.11, 0.80), pos=(0.435, 0.815, 0.0), mat=MAT_CRATE_TRIM),
    }


def build_station_veggies() -> dict[str, trimesh.Trimesh]:
    """Veggie market stand: Tomatoes, Lettuce/Broccoli, and Carrots."""
    parts = _produce_crate_base()
    mat_tom = pbr("#EF4444", roughness=0.28)
    mat_green = pbr("#22C55E", roughness=0.62)
    mat_green_dark = pbr("#15803D", roughness=0.66)
    mat_carrot = pbr("#F97316", roughness=0.45)

    # Tomatoes (left-front)
    for i, (x, z) in enumerate([(-0.22, 0.18), (-0.06, 0.22), (-0.18, 0.02)]):
        parts[f"VegTom{i}"] = sphere_part(0.095, pos=(x, 0.88, z), scale=(1.05, 0.88, 1.05), mat=mat_tom)
        parts[f"VegTomStem{i}"] = cyl_y(0.022, 0.03, pos=(x, 0.965, z), sections=6, mat=mat_green_dark)
    # Lettuce heads (back-center)
    for i, (x, z) in enumerate([(-0.14, -0.20), (0.08, -0.18)]):
        parts[f"VegLet{i}"] = sphere_part(0.13, pos=(x, 0.90, z), scale=(1.05, 0.90, 1.05), mat=mat_green)
        parts[f"VegLetLeaf{i}"] = sphere_part(0.09, pos=(x + 0.05, 0.94, z + 0.04), mat=mat_green_dark)
    # Carrots (right)
    for i, (x, z, ry) in enumerate([(0.20, 0.12, 0.35), (0.24, -0.06, -0.25), (0.12, 0.22, 0.15)]):
        parts[f"VegCarrot{i}"] = capsule_y(0.042, 0.18, pos=(x, 0.87, z), rot=(1.35, ry, 0.0), mat=mat_carrot)
        parts[f"VegCarrotLeaf{i}"] = sphere_part(0.045, pos=(x, 0.91, z - 0.11), mat=mat_green_dark)
    return parts


def build_station_fruits() -> dict[str, trimesh.Trimesh]:
    """Fruit stand: Red Apples, Yellow Lemons/Bananas, and Oranges."""
    parts = _produce_crate_base()
    mat_apple = pbr("#DC2626", roughness=0.25)
    mat_lemon = pbr("#FACC15", roughness=0.35)
    mat_orange = pbr("#FB923C", roughness=0.45)
    mat_leaf = pbr("#16A34A", roughness=0.55)

    for i, (x, z) in enumerate([(-0.20, 0.16), (-0.04, 0.20), (-0.18, -0.02)]):
        parts[f"Apple{i}"] = sphere_part(0.095, pos=(x, 0.88, z), scale=(1.0, 0.94, 1.0), mat=mat_apple)
        parts[f"AppleLeaf{i}"] = sphere_part(0.032, pos=(x + 0.02, 0.97, z), scale=(1.4, 0.4, 0.8), mat=mat_leaf)
    for i, (x, z, ry) in enumerate([(0.16, 0.18, 0.5), (0.22, 0.02, -0.4), (0.08, -0.18, 0.2)]):
        parts[f"Lemon{i}"] = sphere_part(0.075, pos=(x, 0.87, z), rot=(0.0, ry, 0.0), scale=(1.45, 0.85, 0.85), mat=mat_lemon)
    for i, (x, z) in enumerate([(-0.14, -0.20), (0.18, -0.18), (0.02, 0.0)]):
        parts[f"Orange{i}"] = sphere_part(0.098, pos=(x, 0.89, z), mat=mat_orange)
    return parts


def build_station_pantry() -> dict[str, trimesh.Trimesh]:
    """Farm Pantry counter: Flour/Rice Sack, Milk Bottle, Butter & Eggs."""
    parts = _base_counter_parts()
    mat_sack = pbr("#FEF3C7", roughness=0.82)
    mat_twine = pbr("#92400E", roughness=0.80)
    mat_milk = pbr("#FFFFFF", roughness=0.18)
    mat_cap = pbr("#2563EB", roughness=0.35)
    mat_butter = pbr("#FDE047", roughness=0.40)
    mat_egg = pbr("#FFFBEB", roughness=0.45)

    # Plump Flour/Rice Sack (left-back)
    parts["SackBody"] = cyl_y(0.18, 0.28, pos=(-0.18, 1.04, -0.10), sections=18, mat=mat_sack)
    parts["SackNeck"] = cyl_y(0.09, 0.04, pos=(-0.18, 1.19, -0.10), sections=16, mat=mat_twine)
    parts["SackFrill"] = sphere_part(0.12, pos=(-0.18, 1.25, -0.10), scale=(1.05, 0.65, 1.05), mat=mat_sack)

    # Tall Milk Bottle (right-back)
    parts["MilkBody"] = cyl_y(0.11, 0.26, pos=(0.21, 1.03, -0.14), sections=18, mat=mat_milk)
    parts["MilkNeck"] = cyl_y(0.06, 0.10, pos=(0.21, 1.20, -0.14), sections=16, mat=mat_milk)
    parts["MilkCap"] = cyl_y(0.068, 0.045, pos=(0.21, 1.26, -0.14), sections=16, mat=mat_cap)

    # Butter & Eggs Tray (front)
    parts["DairyTray"] = box_part((0.56, 0.03, 0.26), pos=(0.08, 0.915, 0.22), mat=MAT_WOOD_DARK)
    parts["Butter"] = box_part((0.18, 0.08, 0.12), pos=(-0.06, 0.97, 0.22), mat=mat_butter)
    for idx, (ex, ez) in enumerate([(0.13, 0.19), (0.23, 0.18), (0.18, 0.27)]):
        parts[f"Egg{idx}"] = sphere_part(0.048, pos=(ex, 0.965, ez), scale=(0.85, 1.15, 0.85), mat=mat_egg)
    return parts


def build_station_cookware() -> dict[str, trimesh.Trimesh]:
    """Cookware rack/cabinet displaying Frying Pan, Copper Saucepan, and Stock Pot."""
    parts = _base_counter_parts(cabinet_mat=MAT_SLATE, top_mat=MAT_STEEL)
    mat_copper = pbr("#D97706", roughness=0.30, metallic=0.72)

    # Frying Pan (left-front)
    parts["RackPanBody"] = cyl_y(0.16, 0.055, pos=(-0.21, 0.93, 0.12), sections=20, mat=MAT_IRON)
    parts["RackPanHandle"] = box_part((0.045, 0.025, 0.24), pos=(-0.21, 0.95, 0.35), rot=(-0.1, 0.0, 0.0), mat=MAT_CHARCOAL)

    # Copper Saucepan (right-front)
    parts["RackSauceBody"] = cyl_y(0.14, 0.11, pos=(0.21, 0.955, 0.12), sections=20, mat=mat_copper)
    parts["RackSauceHandle"] = box_part((0.04, 0.025, 0.22), pos=(0.21, 0.99, 0.33), mat=MAT_STEEL)

    # Tall Stock Pot with lid (back-center)
    parts["RackPotBody"] = cyl_y(0.19, 0.22, pos=(0.0, 1.01, -0.18), sections=22, mat=MAT_STEEL_DARK)
    parts["RackPotLid"] = cyl_y(0.20, 0.025, pos=(0.0, 1.13, -0.18), sections=22, mat=MAT_STEEL)
    parts["RackPotKnob"] = sphere_part(0.035, pos=(0.0, 1.165, -0.18), mat=MAT_BRASS)
    parts["RackPotHL"] = box_part((0.06, 0.025, 0.09), pos=(-0.21, 1.06, -0.18), mat=MAT_IRON)
    parts["RackPotHR"] = box_part((0.06, 0.025, 0.09), pos=(0.21, 1.06, -0.18), mat=MAT_IRON)
    return parts


def build_station_stove() -> dict[str, trimesh.Trimesh]:
    """2-burner commercial gas cooktop stove ready for pans & pots."""
    parts = {
        "Plinth": box_part((0.90, 0.08, 0.90), pos=(0.0, 0.04, 0.0), mat=MAT_PLINTH),
        "StoveBody": box_part((0.94, 0.72, 0.94), pos=(0.0, 0.44, 0.0), mat=MAT_CHARCOAL),
        "StoveTop": box_part((0.96, 0.10, 0.96), pos=(0.0, 0.85, 0.0), mat=MAT_STEEL_DARK),
        "FrontPanel": box_part((0.80, 0.46, 0.04), pos=(0.0, 0.42, 0.475), mat=MAT_IRON),
        "KnobL": cyl_y(0.038, 0.04, pos=(-0.22, 0.72, 0.485), rot=(np.pi / 2, 0.0, 0.0), mat=MAT_BRASS),
        "KnobR": cyl_y(0.038, 0.04, pos=(0.22, 0.72, 0.485), rot=(np.pi / 2, 0.0, 0.0), mat=MAT_BRASS),
    }
    for side, bx in [("L", -0.22), ("R", 0.22)]:
        parts[f"Burner{side}"] = cyl_y(0.16, 0.025, pos=(bx, 0.912, 0.0), sections=20, mat=MAT_BURNER_GLOW)
        parts[f"GrateX{side}"] = box_part((0.36, 0.028, 0.035), pos=(bx, 0.932, 0.0), mat=MAT_IRON)
        parts[f"GrateZ{side}"] = box_part((0.035, 0.028, 0.44), pos=(bx, 0.932, 0.0), mat=MAT_IRON)
    return parts


def build_station_oven() -> dict[str, trimesh.Trimesh]:
    """Commercial baking oven with glowing amber window, rack, and top vents."""
    mat_glow = pbr("#FB923C", roughness=0.22)
    parts = {
        "Plinth": box_part((0.90, 0.08, 0.90), pos=(0.0, 0.04, 0.0), mat=MAT_PLINTH),
        "OvenBody": box_part((0.94, 0.72, 0.94), pos=(0.0, 0.44, 0.0), mat=MAT_CHARCOAL),
        "OvenTop": box_part((0.98, 0.10, 0.98), pos=(0.0, 0.85, 0.0), mat=MAT_STEEL),
        "TopVent1": box_part((0.64, 0.025, 0.08), pos=(0.0, 0.91, -0.32), mat=MAT_IRON),
        "TopVent2": box_part((0.64, 0.025, 0.08), pos=(0.0, 0.91, -0.18), mat=MAT_IRON),
        "OvenDoor": box_part((0.76, 0.48, 0.045), pos=(0.0, 0.38, 0.475), mat=MAT_IRON),
        "OvenGlass": box_part((0.54, 0.28, 0.055), pos=(0.0, 0.37, 0.48), mat=mat_glow),
        "OvenRack": box_part((0.50, 0.025, 0.06), pos=(0.0, 0.36, 0.485), mat=MAT_STEEL_DARK),
        "OvenHandle": box_part((0.62, 0.035, 0.05), pos=(0.0, 0.56, 0.515), mat=MAT_STEEL),
    }
    for i, kx in enumerate([-0.24, 0.0, 0.24]):
        parts[f"OvenKnob{i}"] = cyl_y(0.036, 0.04, pos=(kx, 0.72, 0.485), rot=(np.pi / 2, 0.0, 0.0), mat=MAT_BRASS)
    return parts


def build_station_sink() -> dict[str, trimesh.Trimesh]:
    """Stainless steel kitchen sink with water basin and curved chrome faucet."""
    mat_water = pbr("#38BDF8", roughness=0.15, metallic=0.10)
    mat_basin = pbr("#64748B", roughness=0.40, metallic=0.55)
    parts = {
        "Plinth": box_part((0.90, 0.08, 0.90), pos=(0.0, 0.04, 0.0), mat=MAT_PLINTH),
        "Cabinet": box_part((0.94, 0.72, 0.94), pos=(0.0, 0.44, 0.0), mat=MAT_WOOD_WARM),
        "FrontDoor": box_part((0.72, 0.52, 0.04), pos=(0.0, 0.44, 0.475), mat=MAT_WOOD_DARK),
        "FrontHandle": box_part((0.18, 0.035, 0.04), pos=(0.0, 0.60, 0.505), mat=MAT_BRASS),
        # Stainless rim around recessed basin
        "RimN": box_part((0.98, 0.10, 0.24), pos=(0.0, 0.85, -0.37), mat=MAT_STEEL),
        "RimS": box_part((0.98, 0.10, 0.16), pos=(0.0, 0.85, 0.41), mat=MAT_STEEL),
        "RimW": box_part((0.16, 0.10, 0.58), pos=(-0.41, 0.85, 0.04), mat=MAT_STEEL),
        "RimE": box_part((0.16, 0.10, 0.58), pos=(0.41, 0.85, 0.04), mat=MAT_STEEL),
        "BasinFloor": box_part((0.68, 0.04, 0.58), pos=(0.0, 0.79, 0.04), mat=mat_basin),
        "Water": box_part((0.64, 0.02, 0.54), pos=(0.0, 0.82, 0.04), mat=mat_water),
        # Chrome gooseneck faucet at back rim (z=-0.34)
        "FaucetBase": cyl_y(0.045, 0.05, pos=(0.0, 0.92, -0.34), mat=MAT_STEEL),
        "FaucetStem": cyl_y(0.025, 0.28, pos=(0.0, 1.07, -0.34), mat=MAT_STEEL),
        "FaucetNeck": cyl_y(0.022, 0.20, pos=(0.0, 1.20, -0.25), rot=(1.45, 0.0, 0.0), mat=MAT_STEEL),
        "FaucetTip": cyl_y(0.024, 0.07, pos=(0.0, 1.16, -0.16), mat=MAT_STEEL),
        "TapHot": cyl_y(0.025, 0.04, pos=(-0.12, 0.92, -0.34), mat=pbr("#EF4444", roughness=0.35)),
        "TapCold": cyl_y(0.025, 0.04, pos=(0.12, 0.92, -0.34), mat=pbr("#3B82F6", roughness=0.35)),
    }
    return parts


def build_station_plates() -> dict[str, trimesh.Trimesh]:
    parts = _base_counter_parts()
    for i in range(4):
        y = 0.92 + i * 0.042
        parts[f"Plate{i}"] = cyl_y(0.28, 0.032, pos=(0.0, y, 0.0), sections=24, mat=MAT_CERAMIC_WHITE)
        parts[f"PlateRim{i}"] = cyl_y(0.22, 0.035, pos=(0.0, y + 0.002, 0.0), sections=24, mat=MAT_CERAMIC_RIM)
    return parts


def build_station_trash() -> dict[str, trimesh.Trimesh]:
    parts = {
        "Plinth": box_part((0.90, 0.08, 0.90), pos=(0.0, 0.04, 0.0), mat=MAT_PLINTH),
        "BinBody": box_part((0.92, 0.72, 0.92), pos=(0.0, 0.44, 0.0), mat=MAT_SLATE),
        "BinRim": box_part((0.96, 0.10, 0.96), pos=(0.0, 0.85, 0.0), mat=pbr("#DC2626", roughness=0.45)),
        "BinHole": box_part((0.68, 0.08, 0.68), pos=(0.0, 0.865, 0.0), mat=pbr("#0F172A", roughness=0.90)),
        "BinFlap": box_part((0.62, 0.03, 0.30), pos=(0.0, 0.90, -0.14), rot=(-0.22, 0.0, 0.0), mat=MAT_STEEL),
    }
    return parts


def build_station_serve() -> dict[str, trimesh.Trimesh]:
    """Elegant restaurant pass counter with burgundy serving mat, brass rail, and service bell."""
    mat_mat = pbr("#991B1B", roughness=0.72)
    mat_bell = pbr("#FACC15", roughness=0.20, metallic=0.85)
    parts = _base_counter_parts(cabinet_mat=MAT_WOOD_DARK, top_mat=MAT_BUTCHER_TOP, include_door=True)
    parts["ServeMat"] = box_part((0.62, 0.02, 0.62), pos=(0.0, 0.91, 0.06), mat=mat_mat)
    parts["RailPostL"] = cyl_y(0.022, 0.14, pos=(-0.36, 0.97, -0.36), mat=MAT_BRASS)
    parts["RailPostR"] = cyl_y(0.022, 0.14, pos=(0.36, 0.97, -0.36), mat=MAT_BRASS)
    parts["RailBar"] = cyl_y(0.020, 0.78, pos=(0.0, 1.03, -0.36), rot=(0.0, 0.0, np.pi / 2), mat=MAT_BRASS)
    parts["BellBase"] = cyl_y(0.10, 0.025, pos=(0.24, 0.915, -0.16), sections=20, mat=MAT_IRON)
    parts["BellDome"] = sphere_part(0.085, pos=(0.24, 0.925, -0.16), scale=(1.0, 0.75, 1.0), mat=mat_bell)
    parts["BellButton"] = cyl_y(0.02, 0.03, pos=(0.24, 0.995, -0.16), mat=MAT_STEEL)
    return parts


# ---------------------------------------------------------------------------
# C. 13 Benchmark Recipe Dishes (1-to-1 with RECIPES[dish_id].visual_model)
# ---------------------------------------------------------------------------
def build_dish_simple_tomato_soup() -> dict[str, trimesh.Trimesh]:
    """White bowl with vibrant vermilion tomato soup, cream swirl, and basil leaf."""
    mat_bowl = pbr("#F8FAFC", roughness=0.22)
    mat_soup = pbr("#EA580C", roughness=0.25)
    mat_cream = pbr("#FEF9C3", roughness=0.35)
    mat_basil = pbr("#16A34A", roughness=0.55)
    return {
        "Plate": cyl_y(0.27, 0.03, pos=(0.0, 0.015, 0.0), sections=24, mat=MAT_CERAMIC_WHITE),
        "Bowl": cyl_y(0.20, 0.13, pos=(0.0, 0.09, 0.0), sections=22, mat=mat_bowl),
        "Soup": cyl_y(0.175, 0.02, pos=(0.0, 0.15, 0.0), sections=22, mat=mat_soup),
        "CreamSwirl": cyl_y(0.08, 0.024, pos=(0.0, 0.154, 0.0), sections=16, mat=mat_cream),
        "BasilLeaf": sphere_part(0.045, pos=(0.02, 0.172, -0.01), scale=(1.3, 0.35, 0.8), mat=mat_basil),
    }


def build_dish_tarte_tatin() -> dict[str, trimesh.Trimesh]:
    """Cream plate with caramelized amber dome tart, caramel rim, and radiating apple wedges."""
    mat_plate = pbr("#FEF3C7", roughness=0.25)
    mat_crust = pbr("#D97706", roughness=0.55)
    mat_caramel = pbr("#78350F", roughness=0.25)
    mat_apple = pbr("#F59E0B", roughness=0.35)
    mat_cherry = pbr("#DC2626", roughness=0.35)
    parts: dict[str, trimesh.Trimesh] = {
        "Plate": cyl_y(0.28, 0.032, pos=(0.0, 0.016, 0.0), sections=24, mat=mat_plate),
        "CaramelRing": cyl_y(0.22, 0.022, pos=(0.0, 0.038, 0.0), sections=24, mat=mat_caramel),
        "PastryBase": cyl_y(0.195, 0.040, pos=(0.0, 0.055, 0.0), sections=24, mat=mat_crust),
        "TartDome": sphere_part(0.175, pos=(0.0, 0.080, 0.0), scale=(1.0, 0.30, 1.0), mat=mat_caramel),
    }
    for i in range(6):
        ang = i * (np.pi / 3.0)
        parts[f"AppleWedge{i}"] = box_part(
            (0.115, 0.036, 0.060),
            pos=(0.08 * np.cos(ang), 0.122, 0.08 * np.sin(ang)),
            rot=(0.12, -ang, 0.0),
            mat=mat_apple,
        )
    parts["CenterGlaze"] = sphere_part(0.045, pos=(0.0, 0.140, 0.0), scale=(1.0, 0.55, 1.0), mat=mat_cherry)
    return parts


def build_dish_golden_stew_rice() -> dict[str, trimesh.Trimesh]:
    """50/50 split on warm plate: snow-white rice dome left + dark mahogany ragu & carrot coins right."""
    mat_plate = pbr("#E2E8F0", roughness=0.22)
    mat_rice = pbr("#FFFFFF", roughness=0.58)
    mat_ragu = pbr("#7C2D12", roughness=0.32)
    mat_carrot = pbr("#F97316", roughness=0.45)
    mat_meat = pbr("#451A03", roughness=0.55)
    mat_herb = pbr("#16A34A", roughness=0.55)
    return {
        "Plate": cyl_y(0.285, 0.032, pos=(0.0, 0.016, 0.0), sections=24, mat=mat_plate),
        "PlateRim": cyl_y(0.290, 0.018, pos=(0.0, 0.025, 0.0), sections=24, mat=pbr("#B45309", roughness=0.4)),
        "RaguPool": cyl_y(0.22, 0.024, pos=(0.035, 0.036, 0.0), sections=22, mat=mat_ragu),
        "RiceDome": sphere_part(0.145, pos=(-0.095, 0.110, -0.01), scale=(0.95, 0.65, 1.08), mat=mat_rice),
        "HerbTop": sphere_part(0.026, pos=(-0.095, 0.200, -0.01), scale=(1.2, 0.45, 0.8), mat=mat_herb),
        "MeatChunk1": box_part((0.065, 0.050, 0.060), pos=(0.09, 0.065, -0.06), rot=(0.2, 0.4, 0.0), mat=mat_meat),
        "MeatChunk2": box_part((0.070, 0.052, 0.055), pos=(0.11, 0.065, 0.06), rot=(-0.1, 0.9, 0.1), mat=mat_meat),
        "Carrot1": cyl_y(0.036, 0.022, pos=(0.05, 0.058, 0.02), rot=(0.2, 0.0, 0.1), mat=mat_carrot),
        "Carrot2": cyl_y(0.034, 0.022, pos=(0.14, 0.058, 0.0), rot=(-0.2, 0.3, 0.0), mat=mat_carrot),
        "Carrot3": cyl_y(0.032, 0.022, pos=(0.06, 0.058, -0.11), rot=(0.1, 0.0, -0.2), mat=mat_carrot),
    }


def build_dish_citrus_cream_fish() -> dict[str, trimesh.Trimesh]:
    """Dark slate-blue plate with seared cyan-white fish fillet, lemon cream sauce, carrot batons, and lemon wedge."""
    mat_plate = pbr("#1E3A5F", roughness=0.25)
    mat_sauce = pbr("#FEF08A", roughness=0.30)
    mat_fish = pbr("#7DD3FC", roughness=0.40)
    mat_sear = pbr("#0284C7", roughness=0.50)
    mat_carrot = pbr("#F97316", roughness=0.45)
    mat_lemon = pbr("#FACC15", roughness=0.35)
    return {
        "Plate": cyl_y(0.28, 0.032, pos=(0.0, 0.016, 0.0), sections=24, mat=mat_plate),
        "CreamPool": cyl_y(0.20, 0.020, pos=(0.0, 0.036, 0.01), sections=22, mat=mat_sauce),
        "FishFillet": box_part((0.30, 0.060, 0.125), pos=(-0.01, 0.072, -0.02), rot=(0.0, -0.22, 0.0), mat=mat_fish),
        "GrillStripe1": box_part((0.035, 0.065, 0.130), pos=(-0.07, 0.075, -0.035), rot=(0.0, -0.22, 0.0), mat=mat_sear),
        "GrillStripe2": box_part((0.035, 0.065, 0.130), pos=(0.04, 0.075, -0.01), rot=(0.0, -0.22, 0.0), mat=mat_sear),
        "CarrotBaton1": box_part((0.12, 0.030, 0.030), pos=(-0.08, 0.060, 0.11), rot=(0.0, 0.35, 0.0), mat=mat_carrot),
        "CarrotBaton2": box_part((0.12, 0.030, 0.030), pos=(0.02, 0.060, 0.13), rot=(0.0, -0.2, 0.0), mat=mat_carrot),
        "CarrotBaton3": box_part((0.11, 0.030, 0.030), pos=(0.11, 0.060, 0.09), rot=(0.0, 0.6, 0.0), mat=mat_carrot),
        "LemonWedge": sphere_part(0.055, pos=(0.05, 0.115, -0.03), scale=(1.2, 0.65, 0.65), rot=(0.0, 0.5, 0.2), mat=mat_lemon),
    }


def build_dish_scratch_ramen() -> dict[str, trimesh.Trimesh]:
    """Deep charcoal ramen bowl with crimson stripe, broth, noodles, egg half, meat, and mushroom."""
    mat_bowl = pbr("#1E293B", roughness=0.28)
    mat_broth = pbr("#D97706", roughness=0.25)
    mat_noodle = pbr("#FDE047", roughness=0.58)
    mat_meat = pbr("#7C2D12", roughness=0.60)
    mat_egg = pbr("#FEF9C3", roughness=0.45)
    mat_yolk = pbr("#F59E0B", roughness=0.40)
    mat_green = pbr("#22C55E", roughness=0.55)
    return {
        "Bowl": cyl_y(0.23, 0.15, pos=(0.0, 0.075, 0.0), sections=24, mat=mat_bowl),
        "BowlStripe": cyl_y(0.235, 0.03, pos=(0.0, 0.11, 0.0), sections=24, mat=pbr("#DC2626", roughness=0.35)),
        "Broth": cyl_y(0.205, 0.02, pos=(0.0, 0.145, 0.0), sections=22, mat=mat_broth),
        "Noodles": sphere_part(0.14, pos=(-0.02, 0.15, 0.02), scale=(1.1, 0.42, 1.0), subdivisions=1, mat=mat_noodle),
        "Chashu1": cyl_y(0.065, 0.025, pos=(0.07, 0.165, -0.05), rot=(0.25, 0.0, 0.0), sections=14, mat=mat_meat),
        "Chashu2": cyl_y(0.055, 0.025, pos=(0.09, 0.172, 0.03), rot=(0.2, 0.0, -0.2), sections=14, mat=mat_meat),
        "EggWhite": sphere_part(0.06, pos=(-0.08, 0.168, -0.07), scale=(1.1, 0.45, 0.85), subdivisions=1, mat=mat_egg),
        "EggYolk": sphere_part(0.03, pos=(-0.08, 0.184, -0.07), scale=(1.0, 0.5, 1.0), subdivisions=1, mat=mat_yolk),
        "Scallion": cyl_y(0.035, 0.025, pos=(0.04, 0.172, 0.07), sections=12, mat=mat_green),
        "MushroomCap": sphere_part(0.045, pos=(-0.08, 0.168, 0.06), scale=(1.0, 0.55, 1.0), subdivisions=1, mat=pbr("#5C3A21", roughness=0.65)),
    }


def build_dish_mushroom_risotto() -> dict[str, trimesh.Trimesh]:
    """Wide silver-rimmed plate with creamy golden risotto dome & dark seared mushroom caps."""
    mat_rim = pbr("#64748B", roughness=0.30, metallic=0.35)
    mat_risotto = pbr("#FDE68A", roughness=0.52)
    mat_shroom = pbr("#5C3A21", roughness=0.62)
    mat_stem = pbr("#D6D3D1", roughness=0.60)
    mat_herb = pbr("#16A34A", roughness=0.55)
    parts: dict[str, trimesh.Trimesh] = {
        "PlateRim": cyl_y(0.285, 0.028, pos=(0.0, 0.014, 0.0), sections=24, mat=mat_rim),
        "PlateInner": cyl_y(0.245, 0.032, pos=(0.0, 0.018, 0.0), sections=24, mat=MAT_CERAMIC_WHITE),
        "RisottoMound": sphere_part(0.185, pos=(0.0, 0.088, 0.0), scale=(1.05, 0.36, 1.05), mat=mat_risotto),
    }
    coords = [(-0.08, -0.05), (0.09, -0.04), (-0.06, 0.08), (0.07, 0.07), (0.0, 0.0)]
    for i, (mx, mz) in enumerate(coords):
        h = 0.138 if i == 4 else 0.116
        parts[f"ShroomStem{i}"] = cyl_y(0.018, 0.032, pos=(mx, h - 0.012, mz), sections=10, mat=mat_stem)
        parts[f"ShroomCap{i}"] = sphere_part(0.048, pos=(mx, h + 0.008, mz), scale=(1.05, 0.55, 1.05), subdivisions=1, mat=mat_shroom)
    parts["Herb"] = sphere_part(0.032, pos=(0.02, 0.168, 0.01), scale=(1.3, 0.4, 0.8), subdivisions=1, mat=mat_herb)
    return parts


def build_dish_french_fruit_tart() -> dict[str, trimesh.Trimesh]:
    """Golden fluted tart shell filled with pale vanilla custard & concentric berry + apple ring."""
    mat_crust = pbr("#D97706", roughness=0.58)
    mat_custard = pbr("#FEF9C3", roughness=0.35)
    mat_berry = pbr("#E11D48", roughness=0.35)
    mat_apple = pbr("#F87171", roughness=0.35)
    mat_glaze = pbr("#BE123C", roughness=0.18)
    parts: dict[str, trimesh.Trimesh] = {
        "Plate": cyl_y(0.28, 0.028, pos=(0.0, 0.014, 0.0), sections=24, mat=MAT_CERAMIC_WHITE),
        "TartBase": cyl_y(0.22, 0.055, pos=(0.0, 0.050, 0.0), sections=24, mat=mat_crust),
        "CustardFill": cyl_y(0.195, 0.028, pos=(0.0, 0.076, 0.0), sections=22, mat=mat_custard),
    }
    for i in range(8):
        ang = i * (np.pi / 4.0)
        parts[f"Berry{i}"] = sphere_part(
            0.036, pos=(0.135 * np.cos(ang), 0.105, 0.135 * np.sin(ang)), subdivisions=1, mat=mat_berry
        )
    for i in range(6):
        ang = i * (np.pi / 3.0) + 0.25
        parts[f"AppleSlice{i}"] = box_part(
            (0.075, 0.022, 0.042),
            pos=(0.072 * np.cos(ang), 0.105, 0.072 * np.sin(ang)),
            rot=(0.15, -ang, 0.0),
            mat=mat_apple,
        )
    parts["CenterGlaze"] = cyl_y(0.048, 0.022, pos=(0.0, 0.112, 0.0), sections=16, mat=mat_glaze)
    return parts


def build_dish_seafood_bouillabaisse() -> dict[str, trimesh.Trimesh]:
    """Deep terracotta pot-bowl with rust-red broth, cyan fish chunks, baguette crostini, and lemon."""
    mat_bowl = pbr("#B45309", roughness=0.45)
    mat_broth = pbr("#EF4444", roughness=0.22)
    mat_fish = pbr("#38BDF8", roughness=0.35)
    mat_bread_crust = pbr("#D97706", roughness=0.65)
    mat_bread_crumb = pbr("#FEF3C7", roughness=0.70)
    mat_lemon = pbr("#FACC15", roughness=0.35)
    return {
        "Bowl": cyl_y(0.24, 0.145, pos=(0.0, 0.0725, 0.0), sections=24, mat=mat_bowl),
        "BowlLip": cyl_y(0.252, 0.020, pos=(0.0, 0.140, 0.0), sections=24, mat=pbr("#78350F", roughness=0.45)),
        "Broth": cyl_y(0.215, 0.022, pos=(0.0, 0.148, 0.0), sections=22, mat=mat_broth),
        "Fish1": box_part((0.085, 0.042, 0.055), pos=(-0.05, 0.158, 0.05), rot=(0.1, 0.4, 0.0), mat=mat_fish),
        "Fish2": box_part((0.075, 0.042, 0.052), pos=(0.04, 0.158, -0.06), rot=(-0.1, -0.3, 0.0), mat=mat_fish),
        "BreadCrust": box_part((0.15, 0.036, 0.085), pos=(0.08, 0.178, 0.06), rot=(0.25, 0.4, -0.18), mat=mat_bread_crust),
        "BreadCrumb": box_part((0.13, 0.040, 0.070), pos=(0.08, 0.181, 0.06), rot=(0.25, 0.4, -0.18), mat=mat_bread_crumb),
        "LemonWedge": sphere_part(0.052, pos=(-0.08, 0.172, -0.05), scale=(1.2, 0.65, 0.65), rot=(0.2, 0.6, 0.0), mat=mat_lemon),
    }


def build_dish_seafood_meat_paella() -> dict[str, trimesh.Trimesh]:
    """Wide black paella pan with red handles, vibrant saffron-yellow rice, red meat & cyan seafood."""
    mat_pan = pbr("#0F172A", roughness=0.40, metallic=0.65)
    mat_handle = pbr("#DC2626", roughness=0.35)
    mat_rice = pbr("#EAB308", roughness=0.55)
    mat_meat = pbr("#991B1B", roughness=0.55)
    mat_fish = pbr("#0284C7", roughness=0.35)
    mat_lemon = pbr("#FEF08A", roughness=0.35)
    parts: dict[str, trimesh.Trimesh] = {
        "Pan": cyl_y(0.26, 0.065, pos=(0.0, 0.0325, 0.0), sections=24, mat=mat_pan),
        "HandleL": box_part((0.06, 0.025, 0.08), pos=(-0.275, 0.05, 0.0), mat=mat_handle),
        "HandleR": box_part((0.06, 0.025, 0.08), pos=(0.275, 0.05, 0.0), mat=mat_handle),
        "SaffronRice": cyl_y(0.235, 0.040, pos=(0.0, 0.056, 0.0), sections=24, mat=mat_rice),
    }
    for i in range(4):
        ang = i * (np.pi / 2.0) + 0.3
        parts[f"Meat{i}"] = box_part(
            (0.065, 0.040, 0.055),
            pos=(0.135 * np.cos(ang), 0.085, 0.135 * np.sin(ang)),
            rot=(0.0, ang, 0.0),
            mat=mat_meat,
        )
        ang2 = ang + np.pi / 4.0
        parts[f"Fish{i}"] = box_part(
            (0.072, 0.038, 0.048),
            pos=(0.135 * np.cos(ang2), 0.085, 0.135 * np.sin(ang2)),
            rot=(0.0, ang2, 0.0),
            mat=mat_fish,
        )
    parts["LemonCenter"] = sphere_part(0.062, pos=(0.0, 0.095, 0.0), scale=(1.1, 0.65, 0.7), mat=mat_lemon)
    return parts


def build_dish_royal_mille_feuille() -> dict[str, trimesh.Trimesh]:
    """Rectangular white dessert plate with 3-tier golden pastry stack, custard, apple slices, berries & ruby glaze."""
    mat_pastry = pbr("#D97706", roughness=0.52)
    mat_custard = pbr("#FEF08A", roughness=0.35)
    mat_glaze = pbr("#BE123C", roughness=0.18)
    mat_berry = pbr("#E11D48", roughness=0.35)
    mat_apple = pbr("#F87171", roughness=0.35)
    parts: dict[str, trimesh.Trimesh] = {
        "Plate": box_part((0.46, 0.030, 0.32), pos=(0.0, 0.015, 0.0), mat=MAT_CERAMIC_WHITE),
        "Pastry1": box_part((0.32, 0.034, 0.19), pos=(0.0, 0.047, 0.0), mat=mat_pastry),
        "Custard1": box_part((0.30, 0.038, 0.175), pos=(0.0, 0.083, 0.0), mat=mat_custard),
        "Pastry2": box_part((0.32, 0.034, 0.19), pos=(0.0, 0.119, 0.0), mat=mat_pastry),
        "Custard2": box_part((0.30, 0.038, 0.175), pos=(0.0, 0.155, 0.0), mat=mat_custard),
        "Pastry3": box_part((0.32, 0.034, 0.19), pos=(0.0, 0.191, 0.0), mat=mat_pastry),
        "RubyGlazeTop": box_part((0.29, 0.018, 0.165), pos=(0.0, 0.214, 0.0), mat=mat_glaze),
    }
    apple_offsets = [(-0.09, 0.085), (0.09, 0.085), (-0.09, -0.085), (0.09, -0.085)]
    for i, (ax, az) in enumerate(apple_offsets):
        parts[f"AppleSlice{i}"] = box_part(
            (0.068, 0.022, 0.044),
            pos=(ax, 0.162, az),
            rot=(0.0, 0.25 if i % 2 == 0 else -0.25, 0.0),
            mat=mat_apple,
        )
    for i, bx in enumerate((-0.09, 0.0, 0.09)):
        parts[f"TopBerry{i}"] = sphere_part(0.030, pos=(bx, 0.240, 0.0), subdivisions=1, mat=mat_berry)
    return parts


def build_dish_lasagna_bolognese() -> dict[str, trimesh.Trimesh]:
    """White rectangular baking dish with layered pasta/ragu/bechamel lasagna block & golden cheese top."""
    mat_dish = pbr("#F1F5F9", roughness=0.22)
    mat_pasta = pbr("#FDE68A", roughness=0.55)
    mat_ragu = pbr("#B91C1C", roughness=0.40)
    mat_bechamel = pbr("#FFFFFF", roughness=0.35)
    mat_cheese = pbr("#EA580C", roughness=0.45)
    mat_basil = pbr("#16A34A", roughness=0.55)
    return {
        "BakingDish": box_part((0.46, 0.065, 0.36), pos=(0.0, 0.0325, 0.0), mat=mat_dish),
        "PastaBottom": box_part((0.38, 0.028, 0.28), pos=(0.0, 0.060, 0.0), mat=mat_pasta),
        "RaguMid": box_part((0.39, 0.042, 0.29), pos=(0.0, 0.095, 0.0), mat=mat_ragu),
        "BechamelMid": box_part((0.385, 0.034, 0.285), pos=(0.0, 0.133, 0.0), mat=mat_bechamel),
        "RaguTop": box_part((0.38, 0.036, 0.28), pos=(0.0, 0.168, 0.0), mat=mat_ragu),
        "BakedCheeseTop": box_part((0.39, 0.032, 0.29), pos=(0.0, 0.200, 0.0), mat=mat_cheese),
        "BasilLeaf": sphere_part(0.042, pos=(0.02, 0.224, 0.0), scale=(1.3, 0.35, 0.8), mat=mat_basil),
    }


def build_dish_beef_wellington() -> dict[str, trimesh.Trimesh]:
    """Oval dark-slate platter with golden pastry Wellington log sliced to expose red beef + dark duxelles."""
    mat_platter = pbr("#1E293B", roughness=0.28)
    mat_pastry = pbr("#D97706", roughness=0.50)
    mat_duxelles = pbr("#3F2312", roughness=0.70)
    mat_beef = pbr("#DC2626", roughness=0.52)
    mat_sauce = pbr("#451A03", roughness=0.18)
    return {
        "Platter": cyl_y(0.28, 0.026, pos=(0.0, 0.013, 0.0), sections=24, mat=mat_platter),
        "DemiGlacePool": cyl_y(0.14, 0.016, pos=(0.08, 0.032, 0.09), sections=18, mat=mat_sauce),
        "PastryLog": cyl_y(0.115, 0.25, pos=(-0.03, 0.125, -0.02), rot=(np.pi / 2.0, 0.0, 0.35), sections=20, mat=mat_pastry),
        "DuxellesCut": cyl_y(0.098, 0.018, pos=(0.025, 0.125, 0.095), rot=(np.pi / 2.0, 0.0, 0.35), sections=20, mat=mat_duxelles),
        "BeefCoreCut": cyl_y(0.072, 0.024, pos=(0.028, 0.125, 0.102), rot=(np.pi / 2.0, 0.0, 0.35), sections=20, mat=mat_beef),
        "ScoreBand1": box_part((0.23, 0.025, 0.030), pos=(-0.05, 0.235, -0.04), rot=(0.0, 0.35, 0.0), mat=pbr("#92400E", roughness=0.45)),
        "ScoreBand2": box_part((0.23, 0.025, 0.030), pos=(-0.02, 0.235, -0.03), rot=(0.0, -0.45, 0.0), mat=pbr("#92400E", roughness=0.45)),
    }


def build_dish_imperial_surf_turf_pie() -> dict[str, trimesh.Trimesh]:
    """Gold-rimmed plate with tall double-crusted pie, cutaway exposing cyan surf + burgundy turf, & red chutney."""
    mat_gold = pbr("#F59E0B", roughness=0.25, metallic=0.75)
    mat_crust = pbr("#B45309", roughness=0.55)
    mat_top_crust = pbr("#D97706", roughness=0.48)
    mat_surf = pbr("#38BDF8", roughness=0.40)
    mat_turf = pbr("#7F1D1D", roughness=0.55)
    mat_chutney = pbr("#E11D48", roughness=0.28)
    return {
        "GoldPlateRim": cyl_y(0.285, 0.024, pos=(0.0, 0.012, 0.0), sections=24, mat=mat_gold),
        "PlateInner": cyl_y(0.250, 0.028, pos=(0.0, 0.015, 0.0), sections=24, mat=MAT_CERAMIC_WHITE),
        "PieBaseCrust": cyl_y(0.185, 0.042, pos=(-0.03, 0.048, -0.02), sections=22, mat=mat_crust),
        "TurfLayer": cyl_y(0.165, 0.055, pos=(-0.03, 0.092, -0.02), sections=22, mat=mat_turf),
        "SurfLayer": cyl_y(0.165, 0.050, pos=(-0.03, 0.140, -0.02), sections=22, mat=mat_surf),
        "PieTopDome": sphere_part(0.182, pos=(-0.03, 0.165, -0.02), scale=(1.0, 0.36, 1.0), mat=mat_top_crust),
        "CrownFinial": sphere_part(0.042, pos=(-0.03, 0.235, -0.02), scale=(1.0, 0.65, 1.0), mat=mat_gold),
        "ChutneyBowl": cyl_y(0.080, 0.045, pos=(0.155, 0.050, 0.115), sections=16, mat=MAT_CERAMIC_WHITE),
        "AppleChutney": sphere_part(0.068, pos=(0.155, 0.072, 0.115), scale=(1.0, 0.55, 1.0), mat=mat_chutney),
    }


def generate_all() -> list[Path]:
    """Generate all .glb assets and return list of written file paths."""
    assets: dict[Path, dict[str, trimesh.Trimesh]] = {
        # Solo RL Chef Character
        MODELS_DIR / "characters" / "chef_player.glb": build_chef_character(
            apron_color="#2563EB", hat_style="toque", accent_color=None, has_mustache=True
        ),
        # Kitchen Room & Modular Culinary Stations
        MODELS_DIR / "kitchen" / "kitchen_room.glb": build_kitchen_room(),
        MODELS_DIR / "kitchen" / "station_counter.glb": build_station_counter(),
        MODELS_DIR / "kitchen" / "station_chop.glb": build_station_chop(),
        MODELS_DIR / "kitchen" / "station_fridge.glb": build_station_fridge(),
        MODELS_DIR / "kitchen" / "station_veggies.glb": build_station_veggies(),
        MODELS_DIR / "kitchen" / "station_fruits.glb": build_station_fruits(),
        MODELS_DIR / "kitchen" / "station_pantry.glb": build_station_pantry(),
        MODELS_DIR / "kitchen" / "station_cookware.glb": build_station_cookware(),
        MODELS_DIR / "kitchen" / "station_stove.glb": build_station_stove(),
        MODELS_DIR / "kitchen" / "station_oven.glb": build_station_oven(),
        MODELS_DIR / "kitchen" / "station_sink.glb": build_station_sink(),
        MODELS_DIR / "kitchen" / "station_plates.glb": build_station_plates(),
        MODELS_DIR / "kitchen" / "station_trash.glb": build_station_trash(),
        MODELS_DIR / "kitchen" / "station_serve.glb": build_station_serve(),
        # All 13 Benchmark Recipe Dishes (1-to-1 with RECIPES)
        MODELS_DIR / "dishes" / "dish_simple_tomato_soup.glb": build_dish_simple_tomato_soup(),
        MODELS_DIR / "dishes" / "dish_tarte_tatin.glb": build_dish_tarte_tatin(),
        MODELS_DIR / "dishes" / "dish_golden_stew_rice.glb": build_dish_golden_stew_rice(),
        MODELS_DIR / "dishes" / "dish_citrus_cream_fish.glb": build_dish_citrus_cream_fish(),
        MODELS_DIR / "dishes" / "dish_scratch_ramen.glb": build_dish_scratch_ramen(),
        MODELS_DIR / "dishes" / "dish_mushroom_risotto.glb": build_dish_mushroom_risotto(),
        MODELS_DIR / "dishes" / "dish_french_fruit_tart.glb": build_dish_french_fruit_tart(),
        MODELS_DIR / "dishes" / "dish_seafood_bouillabaisse.glb": build_dish_seafood_bouillabaisse(),
        MODELS_DIR / "dishes" / "dish_seafood_meat_paella.glb": build_dish_seafood_meat_paella(),
        MODELS_DIR / "dishes" / "dish_royal_mille_feuille.glb": build_dish_royal_mille_feuille(),
        MODELS_DIR / "dishes" / "dish_lasagna_bolognese.glb": build_dish_lasagna_bolognese(),
        MODELS_DIR / "dishes" / "dish_beef_wellington.glb": build_dish_beef_wellington(),
        MODELS_DIR / "dishes" / "dish_imperial_surf_turf_pie.glb": build_dish_imperial_surf_turf_pie(),
    }

    written: list[Path] = []
    for path, parts in assets.items():
        export_scene(parts, path)
        written.append(path)
    return written


if __name__ == "__main__":
    files = generate_all()
    print(f"Generated {len(files)} .glb models:")
    for f in files:
        print(f"  - {f.relative_to(ROOT_DIR)} ({f.stat().st_size} bytes)")
