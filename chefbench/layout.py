"""6x5 compact 1-chef kitchen spatial layout and interaction targeting for ChefBench 3D."""

from __future__ import annotations

from dataclasses import dataclass
import math


COLS = 6
ROWS = 5

# Chef walkable interior rectangle (m) for chef radius 0.30 inside 6x5 perimeter counters.
WALK_MIN_X = -1.70
WALK_MAX_X = 1.70
WALK_MIN_Z = -1.20
WALK_MAX_Z = 1.20


@dataclass(frozen=True)
class StationSpec:
    """Static definition of a kitchen counter/appliance tile."""

    station_id: str
    kind: str
    col: int
    row: int
    x: float
    z: float
    facing_x: float
    facing_z: float
    supply_slots: tuple[str, ...] = ()


def grid_to_world(col: int, row: int) -> tuple[float, float]:
    """Convert (col 0..5, row 0..4) to world (x, z) coordinates."""
    return float(col) - 2.5, float(row) - 2.0


def _make_station(
    station_id: str,
    kind: str,
    col: int,
    row: int,
    fx: float,
    fz: float,
    slots: tuple[str, ...] = (),
) -> StationSpec:
    x, z = grid_to_world(col, row)
    return StationSpec(
        station_id=station_id,
        kind=kind,
        col=col,
        row=row,
        x=x,
        z=z,
        facing_x=fx,
        facing_z=fz,
        supply_slots=slots,
    )


KITCHEN_STATIONS: tuple[StationSpec, ...] = (
    # Row 0 (z = -2.0, facing +Z into kitchen)
    _make_station("counter_0_0", "counter", 0, 0, 0.0, 1.0),
    _make_station("fridge_1_0", "fridge", 1, 0, 0.0, 1.0, ("meat", "fish")),
    _make_station("veggies_2_0", "veggies", 2, 0, 0.0, 1.0, ("tomato", "onion", "carrot", "mushroom")),
    _make_station("fruits_3_0", "fruits", 3, 0, 0.0, 1.0, ("apple", "berry", "lemon")),
    _make_station("pantry_4_0", "pantry", 4, 0, 0.0, 1.0, ("flour", "rice", "milk", "egg")),
    _make_station("counter_5_0", "counter", 5, 0, 0.0, 1.0),
    # Col 0 (x = -2.5, facing +X into kitchen)
    _make_station("cookware_0_1", "cookware", 0, 1, 1.0, 0.0, ("pan", "saucepan", "pot")),
    _make_station("sink_0_2", "sink", 0, 2, 1.0, 0.0),
    _make_station("chop_0_3", "chop", 0, 3, 1.0, 0.0),
    # Col 5 (x = +2.5, facing -X into kitchen)
    _make_station("plates_5_1", "plates", 5, 1, -1.0, 0.0),
    _make_station("serve_5_2", "serve", 5, 2, -1.0, 0.0),
    _make_station("trash_5_3", "trash", 5, 3, -1.0, 0.0),
    # Row 4 (z = +2.0, facing -Z into kitchen)
    _make_station("counter_0_4", "counter", 0, 4, 0.0, -1.0),
    _make_station("stove_1_4", "stove", 1, 4, 0.0, -1.0),
    _make_station("stove_2_4", "stove", 2, 4, 0.0, -1.0),
    _make_station("oven_3_4", "oven", 3, 4, 0.0, -1.0),
    _make_station("counter_4_4", "counter", 4, 4, 0.0, -1.0),
    _make_station("counter_5_4", "counter", 5, 4, 0.0, -1.0),
)

STATION_BY_ID: dict[str, StationSpec] = {s.station_id: s for s in KITCHEN_STATIONS}
STATION_BY_GRID: dict[tuple[int, int], StationSpec] = {(s.col, s.row): s for s in KITCHEN_STATIONS}


def clamp_chef_position(x: float, z: float) -> tuple[float, float]:
    """Clamp chef center inside the walkable 4m x 3m interior floor."""
    return (
        max(WALK_MIN_X, min(WALK_MAX_X, x)),
        max(WALK_MIN_Z, min(WALK_MAX_Z, z)),
    )


def find_target_station(x: float, z: float, yaw: float) -> StationSpec | None:
    """Return the station the chef is facing within reach, with close-proximity fallback.

    Note: In Y-up world coordinates, yaw=0 faces -Z; forward vector is (-sin(yaw), -cos(yaw)).
    """
    fwd_x = -math.sin(yaw)
    fwd_z = -math.cos(yaw)

    best_facing: tuple[float, StationSpec] | None = None
    best_near: tuple[float, StationSpec] | None = None

    for st in KITCHEN_STATIONS:
        dx = st.x - x
        dz = st.z - z
        dist = math.hypot(dx, dz)
        if dist > 1.25:
            continue
        nx = dx / max(dist, 1e-6)
        nz = dz / max(dist, 1e-6)
        dot = fwd_x * nx + fwd_z * nz
        if dot > 0.40 and dist <= 1.25:
            score = dist - 0.90 * dot
            if best_facing is None or score < best_facing[0]:
                best_facing = (score, st)
        if dist <= 1.05:
            if best_near is None or dist < best_near[0]:
                best_near = (dist, st)

    if best_facing is not None:
        return best_facing[1]
    if best_near is not None:
        return best_near[1]
    return None


def approach_point_for_station(station: StationSpec, offset: float = 0.85) -> tuple[float, float, float]:
    """Return walkable (x, z, yaw) standing directly in front of `station` facing it."""
    ax = station.x + station.facing_x * offset
    az = station.z + station.facing_z * offset
    ax, az = clamp_chef_position(ax, az)
    # Face from (ax, az) toward (station.x, station.z) using -Z forward convention
    dx = station.x - ax
    dz = station.z - az
    yaw = math.atan2(-dx, -dz)
    return ax, az, yaw
