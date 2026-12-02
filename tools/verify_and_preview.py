"""Structural validator and offline 3D preview generator for ChefBench 3D assets.

1. Validates all .glb files under chefbench/assets/models (meshes, finite vertices, PBR baseColorFactor, bounds).
2. Renders 3 verification preview PNGs directly from the exported .glb files into previews/:
   - previews/kitchen_topdown.png
   - previews/characters_and_props.png
   - previews/all_13_dishes.png
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from chefbench.layout import KITCHEN_STATIONS

MODELS_DIR = ROOT_DIR / "chefbench" / "assets" / "models"
PREVIEWS_DIR = ROOT_DIR / "previews"


# ---------------------------------------------------------------------------
# 1. Mesh & Bounds Validation
# ---------------------------------------------------------------------------
def extract_scene_triangles(glb_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a .glb file and return (world_triangles [N,3,3], face_rgb [N,3], bounds [2,3])."""
    scene = trimesh.load(glb_path, force="scene")
    assert isinstance(scene, trimesh.Scene), f"{glb_path} did not load as Scene"
    assert len(scene.geometry) > 0, f"{glb_path} has no geometry"

    tri_chunks: list[np.ndarray] = []
    col_chunks: list[np.ndarray] = []

    for node_name in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node_name]
        geom = scene.geometry[geom_name]
        assert isinstance(geom, trimesh.Trimesh), f"{glb_path}:{geom_name} is not Trimesh"
        assert len(geom.vertices) > 0 and len(geom.faces) > 0, f"{glb_path}:{geom_name} is empty"
        assert np.all(np.isfinite(geom.vertices)), f"{glb_path}:{geom_name} has non-finite vertices"

        # Extract PBR baseColorFactor
        mat = getattr(geom.visual, "material", None)
        assert mat is not None, f"{glb_path}:{geom_name} missing material"
        color = getattr(mat, "baseColorFactor", None)
        assert color is not None, f"{glb_path}:{geom_name} missing baseColorFactor"
        rgb = np.asarray(color[:3], dtype=np.float32)
        if rgb.max() > 1.0:
            rgb = rgb / 255.0

        verts_h = np.hstack([geom.vertices, np.ones((len(geom.vertices), 1))])
        verts_w = (transform @ verts_h.T).T[:, :3]
        tris = verts_w[geom.faces]  # (F, 3, 3)

        tri_chunks.append(tris.astype(np.float32))
        col_chunks.append(np.tile(rgb, (len(tris), 1)))

    all_tris = np.concatenate(tri_chunks, axis=0)
    all_cols = np.concatenate(col_chunks, axis=0)
    bmin = all_tris.reshape(-1, 3).min(axis=0)
    bmax = all_tris.reshape(-1, 3).max(axis=0)
    return all_tris, all_cols, np.vstack([bmin, bmax])


def validate_all_glbs() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Validate every .glb file under chefbench/assets/models and return loaded mesh cache."""
    glb_files = sorted(MODELS_DIR.rglob("*.glb"))
    assert len(glb_files) == 28, f"Expected 28 .glb files, found {len(glb_files)}"

    cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for glb in glb_files:
        rel = glb.relative_to(MODELS_DIR).as_posix()
        tris, cols, bounds = extract_scene_triangles(glb)
        bmin, bmax = bounds[0], bounds[1]
        size = bmax - bmin

        if "characters/" in rel:
            assert -0.02 <= bmin[1] <= 0.02, f"{rel} min_y={bmin[1]:.3f} not grounded"
            assert 1.15 <= size[1] <= 1.45, f"{rel} height={size[1]:.3f} out of range"
            assert size[0] <= 0.85 and size[2] <= 0.85, f"{rel} width/depth={size} too wide"
        elif "kitchen_room.glb" in rel:
            assert -3.35 <= bmin[0] <= -3.0 and 3.0 <= bmax[0] <= 3.35, f"{rel} X bounds={bmin[0]}..{bmax[0]}"
            assert -2.85 <= bmin[2] <= -2.5 and 2.5 <= bmax[2] <= 2.85, f"{rel} Z bounds={bmin[2]}..{bmax[2]}"
            assert -0.01 <= bmax[1] <= 1.90, f"{rel} max_y={bmax[1]}"
        elif "station_fridge.glb" in rel:
            assert -0.02 <= bmin[1] <= 0.02, f"{rel} min_y={bmin[1]:.3f} not grounded"
            assert 1.45 <= bmax[1] <= 1.70, f"{rel} max_y={bmax[1]:.3f} out of range"
            assert size[0] <= 1.05 and size[2] <= 1.05, f"{rel} footprint={size} too big"
        elif "kitchen/station_" in rel:
            assert -0.02 <= bmin[1] <= 0.02, f"{rel} min_y={bmin[1]:.3f} not grounded"
            assert 0.88 <= bmax[1] <= 1.55, f"{rel} max_y={bmax[1]:.3f} out of range"
            assert size[0] <= 1.05 and size[2] <= 1.05, f"{rel} footprint={size} too big"
        elif "dishes/" in rel:
            assert -0.02 <= bmin[1] <= 0.02, f"{rel} min_y={bmin[1]:.3f} not grounded"
            assert size[0] <= 0.65 and size[2] <= 0.65, f"{rel} dish size={size} too big"

        cache[rel] = (tris, cols, bounds)
    return cache


# ---------------------------------------------------------------------------
# 2. Vectorized Software 3D Z-Buffer Rasterizer
# ---------------------------------------------------------------------------
def look_at_matrix(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 1.0, 0.0])) -> np.ndarray:
    """Return 4x4 world-to-camera view matrix (Right-handed, camera looks down -Z)."""
    fwd = target - eye
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right = right / np.linalg.norm(right)
    cam_up = np.cross(right, fwd)

    view = np.eye(4, dtype=np.float32)
    view[0, :3] = right
    view[1, :3] = cam_up
    view[2, :3] = -fwd
    view[:3, 3] = -view[:3, :3] @ eye
    return view


def render_triangles(
    tris_list: list[np.ndarray],
    cols_list: list[np.ndarray],
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    fov_deg: float,
    width: int = 960,
    height: int = 540,
    bg_rgb: tuple[int, int, int] = (218, 228, 240),
) -> Image.Image:
    """Rasterize world-space triangles with Z-buffer and directional + hemisphere lighting."""
    tris = np.concatenate(tris_list, axis=0)
    cols = np.concatenate(cols_list, axis=0)

    # Compute world face normals before camera transform
    e1 = tris[:, 1, :] - tris[:, 0, :]
    e2 = tris[:, 2, :] - tris[:, 0, :]
    normals = np.cross(e1, e2)
    n_len = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(n_len, 1e-8)

    # Lighting: warm key directional + sky/ground hemisphere ambient
    light_dir = np.array([-0.35, 0.82, 0.45], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    ndotl = np.clip(np.sum(normals * light_dir, axis=1), 0.0, 1.0)
    hemi = 0.5 + 0.5 * normals[:, 1]
    shade = 0.42 + 0.24 * hemi + 0.56 * ndotl
    lit_cols = np.clip(cols * shade[:, None], 0.0, 1.0)

    # View transform
    view = look_at_matrix(np.array(eye, dtype=np.float32), np.array(target, dtype=np.float32))
    verts = tris.reshape(-1, 3)
    verts_h = np.hstack([verts, np.ones((len(verts), 1), dtype=np.float32)])
    cam = (view @ verts_h.T).T[:, :3].reshape(-1, 3, 3)

    # Near-plane cull & backface cull (in camera space, -Z is forward)
    z_cam = cam[:, :, 2]
    in_front = np.all(z_cam < -0.15, axis=1)
    cam = cam[in_front]
    lit_cols = lit_cols[in_front]

    # Perspective projection
    aspect = float(width) / float(height)
    f = 1.0 / np.tan(np.deg2rad(fov_deg) * 0.5)
    depth = -cam[:, :, 2]  # positive distance in front of camera
    x_ndc = (cam[:, :, 0] * (f / aspect)) / depth
    y_ndc = (cam[:, :, 1] * f) / depth

    sx = (x_ndc + 1.0) * 0.5 * width
    sy = (1.0 - y_ndc) * 0.5 * height

    # Screen-space backface culling (Y is flipped downward, so CW in screen space is front-facing)
    area2 = (sx[:, 1] - sx[:, 0]) * (sy[:, 2] - sy[:, 0]) - (sy[:, 1] - sy[:, 0]) * (sx[:, 2] - sx[:, 0])
    keep = area2 < -1e-4
    sx = sx[keep]
    sy = sy[keep]
    depth = depth[keep]
    lit_cols = lit_cols[keep]
    area2 = area2[keep]

    # Rasterize into buffers
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:, :] = bg_rgb
    zbuf = np.full((height, width), np.inf, dtype=np.float32)

    min_x = np.clip(np.floor(sx.min(axis=1)).astype(np.int32), 0, width - 1)
    max_x = np.clip(np.ceil(sx.max(axis=1)).astype(np.int32), 0, width - 1)
    min_y = np.clip(np.floor(sy.min(axis=1)).astype(np.int32), 0, height - 1)
    max_y = np.clip(np.ceil(sy.max(axis=1)).astype(np.int32), 0, height - 1)

    valid_bbox = (max_x >= min_x) & (max_y >= min_y)
    for i in np.nonzero(valid_bbox)[0]:
        x0, x1 = int(min_x[i]), int(max_x[i])
        y0, y1 = int(min_y[i]), int(max_y[i])
        ax, ay = sx[i, 0], sy[i, 0]
        bx, by = sx[i, 1], sy[i, 1]
        cx, cy = sx[i, 2], sy[i, 2]
        inv_a = 1.0 / area2[i]  # negative

        xs = np.arange(x0, x1 + 1, dtype=np.float32) + 0.5
        ys = np.arange(y0, y1 + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)

        # Edge functions (flipped sign because area2 < 0)
        w0 = ((bx - gx) * (cy - gy) - (by - gy) * (cx - gx)) * inv_a
        w1 = ((cx - gx) * (ay - gy) - (cy - gy) * (ax - gx)) * inv_a
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        # Perspective-correct depth interpolation via 1/z
        inv_z = w0 / depth[i, 0] + w1 / depth[i, 1] + w2 / depth[i, 2]
        pix_z = 1.0 / np.maximum(inv_z, 1e-6)

        sub_zbuf = zbuf[y0 : y1 + 1, x0 : x1 + 1]
        mask = inside & (pix_z < sub_zbuf)
        if not np.any(mask):
            continue

        sub_zbuf[mask] = pix_z[mask]
        col_u8 = np.clip(lit_cols[i] * 255.0, 0, 255).astype(np.uint8)
        sub_img = img[y0 : y1 + 1, x0 : x1 + 1]
        sub_img[mask] = col_u8

    return Image.fromarray(img)


def transform_tris(tris: np.ndarray, basis_rows: list[float], pos: tuple[float, float, float]) -> np.ndarray:
    """Apply 3x3 basis + translation transform to triangles."""
    m = np.array(
        [
            [basis_rows[0], basis_rows[1], basis_rows[2], pos[0]],
            [basis_rows[3], basis_rows[4], basis_rows[5], pos[1]],
            [basis_rows[6], basis_rows[7], basis_rows[8], pos[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    v = tris.reshape(-1, 3)
    vh = np.hstack([v, np.ones((len(v), 1), dtype=np.float32)])
    vw = (m @ vh.T).T[:, :3]
    return vw.reshape(-1, 3, 3)


def build_kitchen_triangles(cache: dict[str, Any]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Assemble full 6x5 kitchen + solo chef triangles directly from `KITCHEN_STATIONS`."""
    tris_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []

    room_t, room_c, _ = cache["kitchen/kitchen_room.glb"]
    tris_list.append(room_t)
    cols_list.append(room_c)

    for st in KITCHEN_STATIONS:
        t, c, _ = cache[f"kitchen/station_{st.kind}.glb"]
        yaw = float(np.arctan2(st.facing_x, st.facing_z))
        cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
        tris_list.append(transform_tris(t, [cy, 0.0, sy, 0.0, 1.0, 0.0, -sy, 0.0, cy], (st.x, 0.0, st.z)))
        cols_list.append(c)

    ct, cc, _ = cache["characters/chef_player.glb"]
    tris_list.append(transform_tris(ct, [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0], (0.0, 0.0, -0.35)))
    cols_list.append(cc)
    return tris_list, cols_list


def generate_previews(cache: dict[str, Any]) -> tuple[Path, Path, Path]:
    """Render all verification preview images and return their paths."""
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Full kitchen top-down render using locked camera pose
    k_tris, k_cols = build_kitchen_triangles(cache)
    p_topdown = PREVIEWS_DIR / "kitchen_topdown.png"
    img_top = render_triangles(
        k_tris,
        k_cols,
        eye=(0.0, 6.9, 4.7),
        target=(0.0, 0.35, 0.15),
        fov_deg=38.0,
        width=960,
        height=540,
        bg_rgb=(210, 224, 238),
    )
    img_top.save(p_topdown)

    # 2. Close-up 3/4 lineup of Chef + Culinary Stations
    lineup: list[tuple[str, tuple[float, float, float], list[float]]] = [
        ("characters/chef_player.glb", (-3.85, 0.0, 0.2), [-1, 0, 0, 0, 1, 0, 0, 0, -1]),
        ("kitchen/station_fridge.glb", (-2.75, 0.0, 0.0), [1, 0, 0, 0, 1, 0, 0, 0, 1]),
        ("kitchen/station_veggies.glb", (-1.65, 0.0, 0.0), [1, 0, 0, 0, 1, 0, 0, 0, 1]),
        ("kitchen/station_fruits.glb", (-0.55, 0.0, 0.0), [1, 0, 0, 0, 1, 0, 0, 0, 1]),
        ("kitchen/station_pantry.glb", (0.55, 0.0, 0.0), [1, 0, 0, 0, 1, 0, 0, 0, 1]),
        ("kitchen/station_cookware.glb", (1.65, 0.0, 0.0), [1, 0, 0, 0, 1, 0, 0, 0, 1]),
        ("kitchen/station_oven.glb", (2.75, 0.0, 0.0), [1, 0, 0, 0, 1, 0, 0, 0, 1]),
        ("kitchen/station_sink.glb", (3.85, 0.0, 0.0), [1, 0, 0, 0, 1, 0, 0, 0, 1]),
    ]
    # Add clean studio floor plane for lineup
    studio_floor = trimesh.creation.box(extents=(10.2, 0.08, 3.6))
    studio_floor.apply_translation((0.0, -0.04, 0.0))
    sf_tris = studio_floor.vertices[studio_floor.faces].astype(np.float32)
    sf_cols = np.tile(np.array([0.85, 0.78, 0.68], dtype=np.float32), (len(sf_tris), 1))

    l_tris = [sf_tris]
    l_cols = [sf_cols]
    for rel, pos, basis in lineup:
        t, c, _ = cache[rel]
        l_tris.append(transform_tris(t, basis, pos))
        l_cols.append(c)

    p_lineup = PREVIEWS_DIR / "characters_and_props.png"
    img_lineup = render_triangles(
        l_tris,
        l_cols,
        eye=(0.0, 2.55, 7.6),
        target=(0.0, 0.65, 0.0),
        fov_deg=36.0,
        width=960,
        height=540,
        bg_rgb=(226, 232, 240),
    )
    img_lineup.save(p_lineup)

    # 3. 5x3 Gallery of all 13 Benchmark Dishes (using exact Order Card camera pose)
    dish_ids = [
        "simple_tomato_soup",
        "tarte_tatin",
        "golden_stew_rice",
        "citrus_cream_fish",
        "scratch_ramen",
        "mushroom_risotto",
        "french_fruit_tart",
        "seafood_bouillabaisse",
        "seafood_meat_paella",
        "royal_mille_feuille",
        "lasagna_bolognese",
        "beef_wellington",
        "imperial_surf_turf_pie",
    ]
    tile_w, tile_h = 200, 176
    cap_h = 26
    cols_n, rows_n = 5, 3
    gallery = Image.new("RGB", (cols_n * tile_w, rows_n * (tile_h + cap_h)), (15, 23, 42))
    draw = ImageDraw.Draw(gallery)
    try:
        font = ImageFont.truetype("arialbd.ttf", 13)
    except OSError:
        font = ImageFont.load_default()

    for idx, did in enumerate(dish_ids):
        rel = f"dishes/dish_{did}.glb"
        dt, dc, _ = cache[rel]
        tile_img = render_triangles(
            [dt],
            [dc],
            eye=(0.0, 0.62, 0.72),
            target=(0.0, 0.10, 0.0),
            fov_deg=34.0,
            width=tile_w,
            height=tile_h,
            bg_rgb=(30, 41, 59),
        )
        gx = (idx % cols_n) * tile_w
        gy = (idx // cols_n) * (tile_h + cap_h)
        gallery.paste(tile_img, (gx, gy))
        draw.rectangle([gx, gy + tile_h, gx + tile_w - 1, gy + tile_h + cap_h - 1], fill=(15, 23, 42))
        draw.text((gx + 6, gy + tile_h + 5), f"{idx + 1}. {did}", fill=(248, 250, 252), font=font)

    p_dishes = PREVIEWS_DIR / "all_13_dishes.png"
    gallery.save(p_dishes)
    return p_topdown, p_lineup, p_dishes


if __name__ == "__main__":
    mesh_cache = validate_all_glbs()
    print(f"[OK] Validated {len(mesh_cache)} .glb files (meshes, PBR colors, bounds).")
    top_png, lineup_png, dishes_png = generate_previews(mesh_cache)
    print(f"[OK] Rendered previews:\n  - {top_png}\n  - {lineup_png}\n  - {dishes_png}")
