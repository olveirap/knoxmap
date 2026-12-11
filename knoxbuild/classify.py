"""Automatic spatial classification of neighborhood presets (City, Town, Suburb, Rural).

Analyzes a map's cached OSM geometry (buildings, POIs, street network) and
optional cached ESA WorldCover raster on a metric analysis grid (default 300 m,
aligned to Project Zomboid's 300-tile cell scale). Selects the area-dominant
global baseline preset and emits editable, simplified override polygons in
`<map_name>_zones.json` for sub-regions that deviate from that baseline.

Designed to run both standalone (CLI / API) and incrementally on already-built
maps in `output/<map>/` with zero network calls, preserving manually drawn
user zones and invalidating only the affected downstream pipeline stages.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter, deque
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, unary_union

import knoxfiles
from generator import osm
from generator.rendering.projection import Projector

from . import mapstate, zones
from .areas import parts
from .settings import PRESETS, Settings

# Ordered class indices used internally on the 2D classification grid.
CLASS_NAMES = ("rural", "suburb", "town", "city")
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
CLASS_LABELS = {"city": "City", "town": "Town", "suburb": "Suburb", "rural": "Rural"}

# Preset knobs that actually vary across PRESETS (all are in zones.OVERRIDABLE).
_PRESET_KNOBS = tuple(
    key for key in zones.OVERRIDABLE
    if len({getattr(p, key) for p in PRESETS.values()}) > 1
)

# Terrain-stage knobs whose change requires re-running Generate map.
_RENDER_PRESET_KNOBS = frozenset({"tree_density"})

# Drivable street highway types for street-topology metrics.
_STREET_HIGHWAYS = frozenset({
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "unclassified", "residential", "living_street", "road",
    "motorway_link", "trunk_link", "primary_link", "secondary_link",
    "tertiary_link",
})

# Natural & infrastructure linear barriers that form neighborhood boundaries.
_BOUNDARY_HIGHWAYS = frozenset({
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "motorway_link", "trunk_link", "primary_link", "secondary_link",
    "tertiary_link",
})
_BOUNDARY_WATERWAYS = frozenset({"river", "canal", "stream"})
_BOUNDARY_RAILWAYS = frozenset({"rail", "light_rail", "subway", "tram"})

# Building / amenity / landuse tags indicating commercial, civic, or urban POI activity.
_COMMERCIAL_BUILDINGS = frozenset({
    "commercial", "retail", "office", "supermarket", "hotel", "civic",
    "public", "hospital", "university", "college", "department_store",
    "mall", "kiosk", "train_station", "transportation", "cinema", "theatre",
})
_COMMERCIAL_AMENITIES = frozenset({
    "restaurant", "cafe", "bar", "pub", "fast_food", "bank", "pharmacy",
    "hospital", "clinic", "cinema", "theatre", "marketplace", "post_office",
    "townhall", "courthouse", "police", "fire_station", "library",
    "university", "college", "fuel", "nightclub",
})

# ESA WorldCover 2021 class codes.
_WC_BUILT = 50
_WC_VEG_CROP = (10, 20, 30, 40)

# Morphological & POI classification thresholds.
CITY_BAR = 0.22
CITY_BAR_VERTICAL = 0.14
CITY_LEVELS_P75 = 3.5
CITY_INTERSECTIONS_KM2 = 60.0
CITY_POI_DENSITY_KM2 = 200.0

TOWN_BAR = 0.08
TOWN_COMMERCIAL_RATIO = 0.18
TOWN_LEVELS_P75 = 2.0
TOWN_INTERSECTIONS_KM2 = 30.0
TOWN_DEAD_END_MAX = 0.38
TOWN_POI_DENSITY_KM2 = 40.0

SUBURB_BAR = 0.025
SUBURB_WC_BUILT = 0.15
SUBURB_POI_DENSITY_KM2 = 15.0

_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


@dataclass
class ClassificationResult:
    """Output of spatial classification on a map's features."""
    baseline: str
    zones: list[dict]
    class_shares: dict[str, float]
    grid_shape: tuple[int, int]
    cell_size_m: float
    used_worldcover: bool


def _parse_levels(tags: dict) -> float | None:
    """Extract storey count from OSM `building:levels` or `height` tags."""
    raw = tags.get("building:levels")
    if raw:
        m = _NUM_RE.search(str(raw))
        if m:
            val = float(m.group(0))
            if 0.5 <= val <= 120.0:
                return val
    raw_h = tags.get("height") or tags.get("building:height")
    if raw_h:
        m = _NUM_RE.search(str(raw_h))
        if m:
            val = float(m.group(0))
            if 2.0 <= val <= 400.0:
                return max(1.0, val / 3.2)
    return None


def _is_commercial_or_poi(tags: dict) -> bool:
    if tags.get("shop") or tags.get("office"):
        return True
    if tags.get("building") in _COMMERCIAL_BUILDINGS:
        return True
    if tags.get("amenity") in _COMMERCIAL_AMENITIES:
        return True
    if tags.get("landuse") in ("commercial", "retail"):
        return True
    return False


def _project_coords_batch(proj: Projector, lats: np.ndarray,
                          lons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized equivalent of Projector.to_px for numpy arrays."""
    x_m, y_m = proj._transformer.transform(lons, lats)
    x_m = np.asarray(x_m, dtype=np.float64)
    y_m = np.asarray(y_m, dtype=np.float64)
    if proj.rotation:
        cx = proj.min_x_m + proj.width * proj.meters_per_tile / 2.0
        cy = proj.min_y_m + proj.height * proj.meters_per_tile / 2.0
        a = math.radians(proj.rotation)
        cos_a, sin_a = math.cos(a), math.sin(a)
        dx = x_m - cx
        dy = y_m - cy
        x_m = cx + dx * cos_a - dy * sin_a
        y_m = cy + dx * sin_a + dy * cos_a
    px = (x_m - proj.min_x_m) / proj.meters_per_tile
    py = proj.height - (y_m - proj.min_y_m) / proj.meters_per_tile
    return px, py


def _shoelace_area(xs: np.ndarray, ys: np.ndarray) -> float:
    if len(xs) < 3:
        return 0.0
    return 0.5 * abs(float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))


def _clip_polygon(proj: Projector, shape: dict | None):
    """Selection polygon in rotated tile coordinates (drawn shape or bbox)."""
    if isinstance(shape, dict):
        gtype = shape.get("type")
        coords = shape.get("coordinates") or []
        poly_lists = (
            [coords] if gtype == "Polygon"
            else (coords if gtype == "MultiPolygon" else [])
        )
        shapes = []
        for poly in poly_lists:
            if not poly or len(poly[0]) < 3:
                continue
            ring = [proj.to_px(lat, lon) for lon, lat in poly[0]]
            s = Polygon(ring)
            if not s.is_valid:
                s = s.buffer(0)
            shapes.extend(parts(s))
        if shapes:
            return unary_union(shapes)
    # Clip to the user's drawn bbox so rotated canvas corners outside the
    # selection never skew the baseline or emit stray override zones.
    bbox_ring = [
        proj.to_px(proj.south, proj.west),
        proj.to_px(proj.south, proj.east),
        proj.to_px(proj.north, proj.east),
        proj.to_px(proj.north, proj.west),
    ]
    poly = Polygon(bbox_ring)
    return poly if poly.is_valid else poly.buffer(0)


def _active_cell_mask(proj: Projector, gw: int, gh: int, cell_tiles: float,
                      clip_poly) -> np.ndarray:
    """Boolean mask of analysis cells inside the map's drawn selection."""
    if clip_poly is None or clip_poly.is_empty:
        return np.ones((gh, gw), dtype=bool)
    mask = np.zeros((gh, gw), dtype=bool)
    for r in range(gh):
        y0 = r * cell_tiles
        y1 = min(proj.height, (r + 1) * cell_tiles)
        for c in range(gw):
            x0 = c * cell_tiles
            x1 = min(proj.width, (c + 1) * cell_tiles)
            if clip_poly.intersects(box(x0, y0, x1, y1)):
                mask[r, c] = True
    return mask if mask.any() else np.ones((gh, gw), dtype=bool)


def _sample_worldcover_cells(worldcover_grid: np.ndarray | None,
                             proj: Projector,
                             gw: int, gh: int,
                             cell_tiles: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Sample a north-up WorldCover class array into rotated analysis cells.

    `worldcover_grid` is always north-up over `proj.latlon_bbox()` (as returned
    by `WorldCover.rasterise()`), while the analysis grid lives in `proj`'s
    rotated tile space. Each cell is sampled on a 4x4 sub-grid in tile space
    and inverted through `proj.to_latlon_many()` so WorldCover aligns exactly
    with rotated streets and buildings.
    """
    if worldcover_grid is None:
        return None
    arr = np.asarray(worldcover_grid)
    if arr.ndim != 2 or arr.size == 0:
        return None
    h, w = arr.shape
    ext_s, ext_w, ext_n, ext_e = proj.latlon_bbox()
    lat_span = max(1e-9, ext_n - ext_s)
    lon_span = max(1e-9, ext_e - ext_w)

    sub = 4
    offsets = (np.arange(sub, dtype=np.float64) + 0.5) / sub
    px_1d = np.clip((np.arange(gw, dtype=np.float64)[:, None] + offsets[None, :]) * cell_tiles,
                    0.0, max(0.0, proj.width - 1e-6)).ravel()
    py_1d = np.clip((np.arange(gh, dtype=np.float64)[:, None] + offsets[None, :]) * cell_tiles,
                    0.0, max(0.0, proj.height - 1e-6)).ravel()
    px_grid, py_grid = np.meshgrid(px_1d, py_1d)
    lats, lons = proj.to_latlon_many(px_grid, py_grid)

    wc_rows = np.clip(((ext_n - lats) / lat_span * h).astype(np.int64), 0, h - 1)
    wc_cols = np.clip(((lons - ext_w) / lon_span * w).astype(np.int64), 0, w - 1)
    sampled = arr[wc_rows, wc_cols].reshape(gh, sub, gw, sub)

    built = (sampled == _WC_BUILT).mean(axis=(1, 3))
    veg = np.isin(sampled, _WC_VEG_CROP).mean(axis=(1, 3))
    return built, veg


def _extract_cell_features(
    features: Sequence[osm.OSMFeature],
    proj: Projector,
    gw: int,
    gh: int,
    cell_tiles: float,
    worldcover_grid: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute per-cell morphological, POI, street topology, and raster features."""
    cell_area_m2 = (cell_tiles * proj.meters_per_tile) ** 2
    cell_area_km2 = cell_area_m2 / 1_000_000.0
    m2_per_tile2 = proj.meters_per_tile ** 2

    building_area_m2 = np.zeros((gh, gw), dtype=np.float64)
    total_entities = np.zeros((gh, gw), dtype=np.int32)
    commercial_entities = np.zeros((gh, gw), dtype=np.int32)
    levels_by_cell: list[list[float]] = [[] for _ in range(gh * gw)]

    # Collect building rings and POI nodes for fast batch projection.
    bldg_rings: list[tuple[list[tuple[float, float]], dict]] = []
    poi_coords: list[tuple[float, float]] = []
    road_ways: list[list[tuple[float, float]]] = []

    for feat in features:
        tags = feat.tags or {}
        if not tags:
            continue
        geom = feat.geometry
        if not geom:
            continue

        if tags.get("building") and tags.get("building") != "no":
            if feat.kind == "way" and len(geom) >= 3:
                bldg_rings.append((geom, tags))
            elif feat.kind == "relation":
                for ring in geom:
                    if isinstance(ring, list) and len(ring) >= 3:
                        bldg_rings.append((ring, tags))
                        break
            continue

        if tags.get("highway") in _STREET_HIGHWAYS and feat.kind == "way" and len(geom) >= 2:
            road_ways.append(geom)
            continue

        if _is_commercial_or_poi(tags):
            if feat.kind == "node" and len(geom) >= 1:
                pt = geom[0] if isinstance(geom[0], (list, tuple)) else geom
                if len(pt) >= 2:
                    poi_coords.append((float(pt[0]), float(pt[1])))
            elif feat.kind == "way" and len(geom) >= 1:
                lat = sum(p[0] for p in geom) / len(geom)
                lon = sum(p[1] for p in geom) / len(geom)
                poi_coords.append((lat, lon))

    # --- 1. Buildings: area, verticality, commercial ratio ---
    if bldg_rings:
        lengths = [len(ring) for ring, _ in bldg_rings]
        total_pts = sum(lengths)
        all_lats = np.empty(total_pts, dtype=np.float64)
        all_lons = np.empty(total_pts, dtype=np.float64)
        idx = 0
        for ring, _ in bldg_rings:
            n = len(ring)
            for k, pt in enumerate(ring):
                all_lats[idx + k] = pt[0]
                all_lons[idx + k] = pt[1]
            idx += n
        all_px, all_py = _project_coords_batch(proj, all_lats, all_lons)

        idx = 0
        for (ring, tags), n in zip(bldg_rings, lengths):
            xs = all_px[idx:idx + n]
            ys = all_py[idx:idx + n]
            idx += n
            cx = float(xs.mean())
            cy = float(ys.mean())
            if not (0.0 <= cx < proj.width and 0.0 <= cy < proj.height):
                continue
            col = min(gw - 1, max(0, int(cx / cell_tiles)))
            row = min(gh - 1, max(0, int(cy / cell_tiles)))
            area_m2 = _shoelace_area(xs, ys) * m2_per_tile2
            # Cap single building contribution to cell area to guard against bad OSM polygons
            building_area_m2[row, col] += min(area_m2, cell_area_m2)
            total_entities[row, col] += 1
            if _is_commercial_or_poi(tags):
                commercial_entities[row, col] += 1
            lvl = _parse_levels(tags)
            if lvl is not None:
                levels_by_cell[row * gw + col].append(lvl)

    # --- 2. Standalone commercial/amenity POIs ---
    if poi_coords:
        poi_lats = np.array([p[0] for p in poi_coords], dtype=np.float64)
        poi_lons = np.array([p[1] for p in poi_coords], dtype=np.float64)
        ppx, ppy = _project_coords_batch(proj, poi_lats, poi_lons)
        valid = (ppx >= 0.0) & (ppx < proj.width) & (ppy >= 0.0) & (ppy < proj.height)
        cols = np.clip((ppx[valid] / cell_tiles).astype(np.int32), 0, gw - 1)
        rows = np.clip((ppy[valid] / cell_tiles).astype(np.int32), 0, gh - 1)
        np.add.at(total_entities, (rows, cols), 1)
        np.add.at(commercial_entities, (rows, cols), 1)

    # --- 3. Street topology: intersection density & dead-end ratio ---
    intersections = np.zeros((gh, gw), dtype=np.int32)
    dead_ends = np.zeros((gh, gw), dtype=np.int32)
    if road_ways:
        # Build quantized node adjacency (degree) in geographic coords (~1.1 m precision).
        neighbors: dict[tuple[int, int], set[tuple[int, int]]] = {}
        for way in road_ways:
            prev_key = None
            for pt in way:
                key = (round(pt[0] * 100000), round(pt[1] * 100000))
                if prev_key is not None and key != prev_key:
                    neighbors.setdefault(prev_key, set()).add(key)
                    neighbors.setdefault(key, set()).add(prev_key)
                prev_key = key
        # Project only nodes with degree == 1 (dead ends) or degree >= 3 (intersections).
        special_keys = [k for k, nbrs in neighbors.items() if len(nbrs) == 1 or len(nbrs) >= 3]
        if special_keys:
            n_lats = np.array([k[0] / 100000.0 for k in special_keys], dtype=np.float64)
            n_lons = np.array([k[1] / 100000.0 for k in special_keys], dtype=np.float64)
            npx, npy = _project_coords_batch(proj, n_lats, n_lons)
            edge_margin = 20.0 / proj.meters_per_tile
            for k, px, py in zip(special_keys, npx, npy):
                if not (0.0 <= px < proj.width and 0.0 <= py < proj.height):
                    continue
                col = min(gw - 1, max(0, int(px / cell_tiles)))
                row = min(gh - 1, max(0, int(py / cell_tiles)))
                deg = len(neighbors[k])
                if deg >= 3:
                    intersections[row, col] += 1
                elif deg == 1:
                    # Exclude nodes near map edges (clipped ways are not cul-de-sacs).
                    if (edge_margin < px < proj.width - edge_margin
                            and edge_margin < py < proj.height - edge_margin):
                        dead_ends[row, col] += 1

    # --- 4. Aggregate derived grids ---
    bar = np.clip(building_area_m2 / max(1.0, cell_area_m2), 0.0, 1.0)
    levels_p75 = np.zeros((gh, gw), dtype=np.float64)
    for idx, lvls in enumerate(levels_by_cell):
        if lvls:
            levels_p75[idx // gw, idx % gw] = float(np.percentile(lvls, 75))
    commercial_ratio = np.where(
        total_entities > 0,
        commercial_entities / np.maximum(1, total_entities),
        0.0,
    )
    poi_density_km2 = commercial_entities / max(1e-6, cell_area_km2)
    intersection_density_km2 = intersections / max(1e-6, cell_area_km2)
    topo_total = intersections + dead_ends
    dead_end_ratio = np.where(topo_total > 0, dead_ends / np.maximum(1, topo_total), 0.0)

    wc = _sample_worldcover_cells(worldcover_grid, proj, gw, gh, cell_tiles)
    if wc is not None:
        wc_built, wc_veg_crop = wc
    else:
        wc_built = np.zeros((gh, gw), dtype=np.float64)
        wc_veg_crop = np.zeros((gh, gw), dtype=np.float64)

    return {
        "bar": bar,
        "levels_p75": levels_p75,
        "commercial_ratio": commercial_ratio,
        "poi_density_km2": poi_density_km2,
        "intersection_density_km2": intersection_density_km2,
        "dead_end_ratio": dead_end_ratio,
        "wc_built": wc_built,
        "wc_veg_crop": wc_veg_crop,
        "has_worldcover": np.array(wc is not None),
    }


def _classify_unit(
    b: float,
    lv: float,
    cm: float,
    ix: float,
    de: float,
    wb: float,
    has_wc: bool,
    poi_km2: float = 0.0,
) -> int:
    """Classify a single spatial unit (grid cell or natural block) into 0..3.

    Combines OSM building morphology, commercial/POI density (which stays
    reliable even where OSM building footprints are sparse), street topology,
    and ESA WorldCover built-up fraction (which separates built-up vs rural
    without falsely promoting unmapped suburbs to city).
    """
    is_built = (
        b >= SUBURB_BAR
        or (has_wc and wb >= SUBURB_WC_BUILT)
        or poi_km2 >= SUBURB_POI_DENSITY_KM2
        or ix >= TOWN_INTERSECTIONS_KM2
    )
    if not is_built:
        return CLASS_TO_ID["rural"]

    # Dense urban core: strong building coverage, verticality, or dense commercial POIs.
    if (b >= CITY_BAR
            or (b >= CITY_BAR_VERTICAL and lv >= CITY_LEVELS_P75)
            or (b >= CITY_BAR_VERTICAL and cm >= 0.30 and ix >= CITY_INTERSECTIONS_KM2)
            or (lv >= 4.0 and (b >= 0.06 or (has_wc and wb >= 0.60)))
            or (poi_km2 >= CITY_POI_DENSITY_KM2
                and (not has_wc or wb >= 0.45 or b >= 0.015 or ix >= 40.0))):
        return CLASS_TO_ID["city"]

    # Mixed-use town / secondary commercial corridor.
    if ((b >= TOWN_BAR and (
            cm >= TOWN_COMMERCIAL_RATIO
            or lv >= TOWN_LEVELS_P75
            or (ix >= TOWN_INTERSECTIONS_KM2 and de <= TOWN_DEAD_END_MAX)))
            or (poi_km2 >= TOWN_POI_DENSITY_KM2
                and (not has_wc or wb >= 0.30 or b >= 0.01 or ix >= 25.0))):
        return CLASS_TO_ID["town"]

    return CLASS_TO_ID["suburb"]


def _classify_grid(feats: dict[str, np.ndarray]) -> np.ndarray:
    """Classify each grid cell into 0=rural, 1=suburb, 2=town, 3=city."""
    bar = feats["bar"]
    levels = feats["levels_p75"]
    comm = feats["commercial_ratio"]
    poi = feats["poi_density_km2"]
    isect = feats["intersection_density_km2"]
    dead = feats["dead_end_ratio"]
    wc_built = feats["wc_built"]
    has_wc = bool(feats["has_worldcover"])

    gh, gw = bar.shape
    grid = np.zeros((gh, gw), dtype=np.uint8)

    for r in range(gh):
        for c in range(gw):
            grid[r, c] = _classify_unit(
                float(bar[r, c]), float(levels[r, c]), float(comm[r, c]),
                float(isect[r, c]), float(dead[r, c]), float(wc_built[r, c]),
                has_wc, float(poi[r, c]),
            )

    return grid


def _majority_smooth(grid: np.ndarray, active: np.ndarray, passes: int = 1) -> np.ndarray:
    """3x3 majority filter over active cells to suppress single-cell speckle."""
    gh, gw = grid.shape
    cur = grid.copy()
    for _ in range(passes):
        nxt = cur.copy()
        for r in range(gh):
            r0, r1 = max(0, r - 1), min(gh, r + 2)
            for c in range(gw):
                if not active[r, c]:
                    continue
                c0, c1 = max(0, c - 1), min(gw, c + 2)
                win_active = active[r0:r1, c0:c1]
                vals = cur[r0:r1, c0:c1][win_active]
                if vals.size == 0:
                    continue
                counts = np.bincount(vals, minlength=len(CLASS_NAMES))
                # Tie-break in favor of the cell's current class for stability.
                best = int(np.argmax(counts))
                if counts[cur[r, c]] == counts[best]:
                    nxt[r, c] = cur[r, c]
                else:
                    nxt[r, c] = best
        cur = nxt
    return cur


def _connected_components(grid: np.ndarray, active: np.ndarray) -> list[tuple[int, list[tuple[int, int]]]]:
    """4-connected components of active cells sharing the same class."""
    gh, gw = grid.shape
    visited = np.zeros((gh, gw), dtype=bool)
    comps: list[tuple[int, list[tuple[int, int]]]] = []
    for r in range(gh):
        for c in range(gw):
            if visited[r, c] or not active[r, c]:
                continue
            cls_id = int(grid[r, c])
            q = deque([(r, c)])
            visited[r, c] = True
            cells: list[tuple[int, int]] = []
            while q:
                cr, cc = q.popleft()
                cells.append((cr, cc))
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if (0 <= nr < gh and 0 <= nc < gw
                            and not visited[nr, nc] and active[nr, nc]
                            and int(grid[nr, nc]) == cls_id):
                        visited[nr, nc] = True
                        q.append((nr, nc))
            comps.append((cls_id, cells))
    return comps


def _absorb_small_patches(grid: np.ndarray, active: np.ndarray,
                          min_patch_cells: int) -> np.ndarray:
    """Merge connected patches smaller than `min_patch_cells` into their dominant neighbor."""
    if min_patch_cells <= 1:
        return grid.copy()
    gh, gw = grid.shape
    cur = grid.copy()
    # Iterate until stable (capped at 4 passes to guarantee termination).
    for _ in range(4):
        changed = False
        for cls_id, cells in _connected_components(cur, active):
            if len(cells) >= min_patch_cells:
                continue
            cell_set = set(cells)
            nbr_counts: Counter[int] = Counter()
            for r, c in cells:
                for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if (0 <= nr < gh and 0 <= nc < gw
                            and active[nr, nc] and (nr, nc) not in cell_set):
                        nbr_counts[int(cur[nr, nc])] += 1
            if not nbr_counts:
                continue
            replacement = nbr_counts.most_common(1)[0][0]
            if replacement != cls_id:
                for r, c in cells:
                    cur[r, c] = replacement
                changed = True
        if not changed:
            break
    return cur


def _preset_diff_settings(target_preset: str, baseline_preset: str) -> dict[str, float | int]:
    """Return OVERRIDABLE settings where `target_preset` differs from `baseline_preset`."""
    base = PRESETS[baseline_preset]
    target = PRESETS[target_preset]
    diff: dict[str, float | int] = {}
    for key in _PRESET_KNOBS:
        val = getattr(target, key)
        if val != getattr(base, key):
            diff[key] = val
    return diff


def _ring_to_wgs84(proj: Projector, coords) -> list[list[float]]:
    """Convert a shapely LinearRing in tile coords to WGS84 [lon, lat] list."""
    pts = list(coords)
    if len(pts) < 4:
        return []
    # Drop closing duplicate if present; Leaflet/zones.py accept open or closed rings.
    if pts[0] == pts[-1]:
        pts = pts[:-1]
    px = np.array([p[0] for p in pts], dtype=np.float64)
    py = np.array([p[1] for p in pts], dtype=np.float64)
    lats, lons = proj.to_latlon_many(px, py)
    return [[round(float(lo), 6), round(float(la), 6)] for lo, la in zip(lons, lats)]


def _polygonize_zones(
    grid: np.ndarray,
    active: np.ndarray,
    baseline_id: int,
    proj: Projector,
    cell_tiles: float,
    min_patch_cells: int,
    clip_poly=None,
) -> list[dict]:
    """Convert contiguous non-baseline regions into simplified WGS84 override zones.

    Because KnoxMap zones carry only an exterior ring and resolve overlaps by
    smallest-area-wins (`knoxbuild/zones.py`), any significant interior hole
    containing baseline cells is also emitted as a smaller baseline zone so it
    correctly overrides the enclosing outer polygon.
    """
    baseline_name = CLASS_NAMES[baseline_id]
    simplify_tol = max(1.0, cell_tiles * 0.25)
    min_poly_area = 0.5 * (cell_tiles ** 2)
    comps = _connected_components(grid, active)

    out_zones: list[dict] = []
    class_counters: Counter[str] = Counter()

    def _emit(poly: Polygon, cls_name: str, diff_settings: dict) -> None:
        if not poly.is_valid:
            poly = poly.buffer(0)
        for part in parts(poly):
            if part.area < min_poly_area:
                continue
            simplified = part.simplify(simplify_tol, preserve_topology=True)
            for sp in parts(simplified):
                if sp.area < min_poly_area:
                    continue
                ring = _ring_to_wgs84(proj, sp.exterior.coords)
                if len(ring) < 3:
                    continue
                class_counters[cls_name] += 1
                label = CLASS_LABELS.get(cls_name, cls_name.title())
                out_zones.append({
                    "name": f"Auto: {label} {class_counters[cls_name]}",
                    "ring": ring,
                    "settings": dict(diff_settings),
                    zones.SOURCE_KEY: "auto",
                    zones.PRESET_KEY: cls_name,
                })

    # Emit non-baseline components and any significant baseline holes enclosed by them.
    baseline_restore_settings = {
        key: getattr(PRESETS[baseline_name], key) for key in _PRESET_KNOBS
    }
    for cls_id, cells in comps:
        if cls_id == baseline_id:
            continue
        cls_name = CLASS_NAMES[cls_id]
        diff = _preset_diff_settings(cls_name, baseline_name)
        if not diff:
            continue
        cell_boxes = [
            box(c * cell_tiles, r * cell_tiles,
                min(proj.width, (c + 1) * cell_tiles),
                min(proj.height, (r + 1) * cell_tiles))
            for r, c in cells
        ]
        merged = unary_union(cell_boxes)
        if clip_poly is not None and not clip_poly.is_empty:
            merged = merged.intersection(clip_poly)
        for part in parts(merged):
            _emit(Polygon(part.exterior), cls_name, diff)
            # Check if this polygon encloses a baseline hole large enough to restore.
            for hole in part.interiors:
                hole_poly = Polygon(hole)
                if hole_poly.area < min_patch_cells * (cell_tiles ** 2) * 0.8:
                    continue
                # Sample centroid to check whether the hole is baseline (not another override class).
                pt = hole_poly.representative_point()
                hc = min(grid.shape[1] - 1, max(0, int(pt.x / cell_tiles)))
                hr = min(grid.shape[0] - 1, max(0, int(pt.y / cell_tiles)))
                if active[hr, hc] and int(grid[hr, hc]) == baseline_id:
                    _emit(hole_poly, baseline_name, baseline_restore_settings)

    return zones.clean(out_zones)


def _extract_boundary_lines(
    features: Sequence[osm.OSMFeature],
    proj: Projector,
    clip_poly,
) -> list[LineString]:
    """Extract major roads, waterways, and railways as simplified tile-space lines."""
    raw_lines: list[list[tuple[float, float]]] = []
    for feat in features:
        tags = feat.tags or {}
        if not tags or not feat.geometry:
            continue
        is_barrier = (
            tags.get("highway") in _BOUNDARY_HIGHWAYS
            or tags.get("waterway") in _BOUNDARY_WATERWAYS
            or tags.get("railway") in _BOUNDARY_RAILWAYS
            or tags.get("natural") in ("coastline", "water")
        )
        if not is_barrier:
            continue
        if feat.kind == "way" and len(feat.geometry) >= 2:
            raw_lines.append(feat.geometry)
        elif feat.kind == "relation" and tags.get("natural") == "water":
            for ring in feat.geometry:
                if isinstance(ring, list) and len(ring) >= 3:
                    raw_lines.append(ring)

    if not raw_lines:
        return []

    lengths = [len(ln) for ln in raw_lines]
    total_pts = sum(lengths)
    all_lats = np.empty(total_pts, dtype=np.float64)
    all_lons = np.empty(total_pts, dtype=np.float64)
    idx = 0
    for ln in raw_lines:
        n = len(ln)
        for k, pt in enumerate(ln):
            all_lats[idx + k] = pt[0]
            all_lons[idx + k] = pt[1]
        idx += n
    all_px, all_py = _project_coords_batch(proj, all_lats, all_lons)

    tol = max(1.0, 12.0 / max(0.1, proj.meters_per_tile))
    clipped: list[LineString] = []
    idx = 0
    for n in lengths:
        xs = all_px[idx:idx + n]
        ys = all_py[idx:idx + n]
        idx += n
        line = LineString(zip(xs.tolist(), ys.tolist()))
        if line.is_empty or line.length < tol:
            continue
        if not clip_poly.intersects(line):
            continue
        cut = line.intersection(clip_poly)
        if cut.is_empty:
            continue
        if isinstance(cut, LineString):
            s = cut.simplify(tol, preserve_topology=False)
            if not s.is_empty and s.length >= tol:
                clipped.append(s)
        else:
            for g in getattr(cut, "geoms", ()) or ():
                if isinstance(g, LineString) and g.length >= tol:
                    s = g.simplify(tol, preserve_topology=False)
                    if not s.is_empty and s.length >= tol:
                        clipped.append(s)
    return clipped


def _build_natural_blocks(
    features: Sequence[osm.OSMFeature],
    proj: Projector,
    clip_poly,
    cell_tiles: float,
) -> list[Polygon] | None:
    """Partition `clip_poly` into street/river/rail-bounded macro-blocks.

    Large undivided rural expanses (> 6 cells) are subdivided with the analysis
    grid while keeping exact street/river edges on their boundary. Tiny slivers
    (e.g. highway ramp triangles) are merged into their longest-edge neighbor.
    Returns None when too few natural barriers exist (caller uses grid mode).
    """
    lines = _extract_boundary_lines(features, proj, clip_poly)
    if not lines:
        return None

    network = unary_union([clip_poly.boundary, *lines])
    raw_polys = [
        p for p in polygonize(network)
        if p.area > 1.0 and clip_poly.contains(p.representative_point())
    ]
    if len(raw_polys) < 2:
        return None

    cell_area = cell_tiles ** 2
    max_block_area = 6.0 * cell_area
    sub_step = cell_tiles * 1.5
    blocks: list[Polygon] = []
    for p in raw_polys:
        if p.area <= max_block_area:
            blocks.append(p)
            continue
        minx, miny, maxx, maxy = p.bounds
        gx0 = int(math.floor(minx / sub_step))
        gx1 = int(math.ceil(maxx / sub_step))
        gy0 = int(math.floor(miny / sub_step))
        gy1 = int(math.ceil(maxy / sub_step))
        for gy in range(gy0, gy1):
            for gx in range(gx0, gx1):
                piece = p.intersection(box(
                    gx * sub_step, gy * sub_step,
                    (gx + 1) * sub_step, (gy + 1) * sub_step,
                ))
                for part in parts(piece):
                    if part.area > 1.0:
                        blocks.append(part)

    # Merge only true geometric slivers (roundabout islands, ramp triangles < ~1500 m2)
    # into their longest-shared-edge neighbor; real urban blocks stay intact so
    # they classify accurately and merge cleanly via unary_union afterwards.
    min_sliver = min(1500.0 / (proj.meters_per_tile ** 2), 0.05 * cell_area)
    large = [b for b in blocks if b.area >= min_sliver]
    slivers = [b for b in blocks if b.area < min_sliver]
    if not large:
        return None
    if slivers:
        tree = STRtree(large)
        for s in slivers:
            cands = tree.query(s)
            best_idx = -1
            best_len = 0.0
            for ci in cands:
                ci_int = int(ci)
                shared = s.boundary.intersection(large[ci_int].boundary).length
                if shared > best_len:
                    best_len = shared
                    best_idx = ci_int
            if best_idx >= 0:
                merged = unary_union([large[best_idx], s])
                ps = parts(merged)
                if ps:
                    large[best_idx] = max(ps, key=lambda q: q.area)
    return large if len(large) >= 2 else None


def _sample_worldcover_blocks(
    worldcover_grid: np.ndarray | None,
    blocks: list[Polygon],
    proj: Projector,
) -> np.ndarray | None:
    """Compute per-block WorldCover Built-up fraction via rasterized block IDs."""
    if worldcover_grid is None or not blocks:
        return None
    arr = np.asarray(worldcover_grid)
    if arr.ndim != 2 or arr.size == 0:
        return None
    from PIL import Image, ImageDraw

    h, w = arr.shape
    ext_s, ext_w, ext_n, ext_e = proj.latlon_bbox()
    lat_span = max(1e-9, ext_n - ext_s)
    lon_span = max(1e-9, ext_e - ext_w)

    # Rasterize block IDs (1..N) onto a compact tile-space canvas.
    scale = min(1.0, 512.0 / max(1, proj.width, proj.height))
    cw = max(16, int(round(proj.width * scale)))
    ch = max(16, int(round(proj.height * scale)))
    canvas = Image.new("I", (cw, ch), 0)
    pen = ImageDraw.Draw(canvas)
    for idx, poly in enumerate(blocks, start=1):
        ring = [(x * scale, y * scale) for x, y in poly.exterior.coords]
        if len(ring) >= 3:
            pen.polygon(ring, fill=idx)
    id_grid = np.asarray(canvas, dtype=np.int32)

    px_1d = (np.arange(cw, dtype=np.float64) + 0.5) / scale
    py_1d = (np.arange(ch, dtype=np.float64) + 0.5) / scale
    px_g, py_g = np.meshgrid(px_1d, py_1d)
    lats, lons = proj.to_latlon_many(px_g, py_g)
    wc_r = np.clip(((ext_n - lats) / lat_span * h).astype(np.int64), 0, h - 1)
    wc_c = np.clip(((lons - ext_w) / lon_span * w).astype(np.int64), 0, w - 1)
    is_built = (arr[wc_r, wc_c] == _WC_BUILT).astype(np.int32)

    flat_ids = id_grid.ravel()
    n_blocks = len(blocks)
    totals = np.bincount(flat_ids, minlength=n_blocks + 1)[1:n_blocks + 1]
    built_counts = np.bincount(flat_ids, weights=is_built.ravel(),
                               minlength=n_blocks + 1)[1:n_blocks + 1]
    return np.where(totals > 0, built_counts / np.maximum(1, totals), 0.0)


def _classify_natural_blocks(
    blocks: list[Polygon],
    features: Sequence[osm.OSMFeature],
    proj: Projector,
    cell_tiles: float,
    worldcover_grid: np.ndarray | None,
    min_patch_cells: int,
    cell_size_m: float,
) -> ClassificationResult:
    """Extract features, smooth on adjacency graph, and polygonize natural blocks."""
    n = len(blocks)
    m2_per_tile2 = proj.meters_per_tile ** 2
    block_area_m2 = np.array([max(1.0, b.area * m2_per_tile2) for b in blocks], dtype=np.float64)
    block_area_km2 = block_area_m2 / 1_000_000.0
    tree = STRtree(blocks)

    building_area_m2 = np.zeros(n, dtype=np.float64)
    total_entities = np.zeros(n, dtype=np.int32)
    commercial_entities = np.zeros(n, dtype=np.int32)
    levels_by_block: list[list[float]] = [[] for _ in range(n)]
    intersections = np.zeros(n, dtype=np.int32)
    dead_ends = np.zeros(n, dtype=np.int32)

    bldg_rings: list[tuple[list[tuple[float, float]], dict]] = []
    poi_coords: list[tuple[float, float]] = []
    road_ways: list[list[tuple[float, float]]] = []

    for feat in features:
        tags = feat.tags or {}
        if not tags or not feat.geometry:
            continue
        geom = feat.geometry
        if tags.get("building") and tags.get("building") != "no":
            if feat.kind == "way" and len(geom) >= 3:
                bldg_rings.append((geom, tags))
            elif feat.kind == "relation":
                for ring in geom:
                    if isinstance(ring, list) and len(ring) >= 3:
                        bldg_rings.append((ring, tags))
                        break
            continue
        if tags.get("highway") in _STREET_HIGHWAYS and feat.kind == "way" and len(geom) >= 2:
            road_ways.append(geom)
            continue
        if _is_commercial_or_poi(tags):
            if feat.kind == "node" and len(geom) >= 1:
                pt = geom[0] if isinstance(geom[0], (list, tuple)) else geom
                if len(pt) >= 2:
                    poi_coords.append((float(pt[0]), float(pt[1])))
            elif feat.kind == "way" and len(geom) >= 1:
                poi_coords.append((
                    sum(p[0] for p in geom) / len(geom),
                    sum(p[1] for p in geom) / len(geom),
                ))

    if bldg_rings:
        lengths = [len(ring) for ring, _ in bldg_rings]
        total_pts = sum(lengths)
        all_lats = np.empty(total_pts, dtype=np.float64)
        all_lons = np.empty(total_pts, dtype=np.float64)
        idx = 0
        for ring, _ in bldg_rings:
            k_len = len(ring)
            for k, pt in enumerate(ring):
                all_lats[idx + k] = pt[0]
                all_lons[idx + k] = pt[1]
            idx += k_len
        all_px, all_py = _project_coords_batch(proj, all_lats, all_lons)

        centroids: list[Point] = []
        areas_m2: list[float] = []
        tags_list: list[dict] = []
        idx = 0
        for (_, tags), k_len in zip(bldg_rings, lengths):
            xs = all_px[idx:idx + k_len]
            ys = all_py[idx:idx + k_len]
            idx += k_len
            centroids.append(Point(float(xs.mean()), float(ys.mean())))
            areas_m2.append(_shoelace_area(xs, ys) * m2_per_tile2)
            tags_list.append(tags)

        b_idx, blk_idx = tree.query(centroids, predicate="intersects")
        seen_b: set[int] = set()
        for bi, blki in zip(b_idx.tolist(), blk_idx.tolist()):
            if bi in seen_b:
                continue
            seen_b.add(bi)
            building_area_m2[blki] += min(areas_m2[bi], block_area_m2[blki])
            total_entities[blki] += 1
            if _is_commercial_or_poi(tags_list[bi]):
                commercial_entities[blki] += 1
            lvl = _parse_levels(tags_list[bi])
            if lvl is not None:
                levels_by_block[blki].append(lvl)

    if poi_coords:
        p_lats = np.array([p[0] for p in poi_coords], dtype=np.float64)
        p_lons = np.array([p[1] for p in poi_coords], dtype=np.float64)
        ppx, ppy = _project_coords_batch(proj, p_lats, p_lons)
        pts = [Point(float(x), float(y)) for x, y in zip(ppx, ppy)]
        p_idx, blk_idx = tree.query(pts, predicate="intersects")
        seen_p: set[int] = set()
        for pi, blki in zip(p_idx.tolist(), blk_idx.tolist()):
            if pi in seen_p:
                continue
            seen_p.add(pi)
            total_entities[blki] += 1
            commercial_entities[blki] += 1

    if road_ways:
        neighbors: dict[tuple[int, int], set[tuple[int, int]]] = {}
        for way in road_ways:
            prev_key = None
            for pt in way:
                key = (round(pt[0] * 100000), round(pt[1] * 100000))
                if prev_key is not None and key != prev_key:
                    neighbors.setdefault(prev_key, set()).add(key)
                    neighbors.setdefault(key, set()).add(prev_key)
                prev_key = key
        special_keys = [k for k, nbrs in neighbors.items() if len(nbrs) == 1 or len(nbrs) >= 3]
        if special_keys:
            n_lats = np.array([k[0] / 100000.0 for k in special_keys], dtype=np.float64)
            n_lons = np.array([k[1] / 100000.0 for k in special_keys], dtype=np.float64)
            npx, npy = _project_coords_batch(proj, n_lats, n_lons)
            edge_margin = 20.0 / proj.meters_per_tile
            pts = [Point(float(x), float(y)) for x, y in zip(npx, npy)]
            n_idx, blk_idx = tree.query(pts, predicate="intersects")
            seen_n: set[int] = set()
            for ni, blki in zip(n_idx.tolist(), blk_idx.tolist()):
                if ni in seen_n:
                    continue
                seen_n.add(ni)
                deg = len(neighbors[special_keys[ni]])
                if deg >= 3:
                    intersections[blki] += 1
                elif deg == 1:
                    px_v, py_v = float(npx[ni]), float(npy[ni])
                    if (edge_margin < px_v < proj.width - edge_margin
                            and edge_margin < py_v < proj.height - edge_margin):
                        dead_ends[blki] += 1

    bar = np.clip(building_area_m2 / block_area_m2, 0.0, 1.0)
    levels_p75 = np.array(
        [float(np.percentile(lvls, 75)) if lvls else 0.0 for lvls in levels_by_block],
        dtype=np.float64,
    )
    comm_ratio = np.where(total_entities > 0, commercial_entities / np.maximum(1, total_entities), 0.0)
    poi_km2 = commercial_entities / np.maximum(1e-6, block_area_km2)
    isect_km2 = intersections / np.maximum(1e-6, block_area_km2)
    topo_total = intersections + dead_ends
    dead_ratio = np.where(topo_total > 0, dead_ends / np.maximum(1, topo_total), 0.0)

    wc_built = _sample_worldcover_blocks(worldcover_grid, blocks, proj)
    has_wc = wc_built is not None
    if wc_built is None:
        wc_built = np.zeros(n, dtype=np.float64)

    labels = np.array([
        _classify_unit(float(bar[i]), float(levels_p75[i]), float(comm_ratio[i]),
                       float(isect_km2[i]), float(dead_ratio[i]),
                       float(wc_built[i]), has_wc, float(poi_km2[i]))
        for i in range(n)
    ], dtype=np.uint8)

    # Build adjacency graph (shared boundary length) to absorb noisy small patches.
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    ai, bi = tree.query(blocks, predicate="intersects")
    for u, v in zip(ai.tolist(), bi.tolist()):
        if u >= v:
            continue
        shared = blocks[u].boundary.intersection(blocks[v].boundary).length
        if shared > 1.0:
            adj[u].append((v, shared))
            adj[v].append((u, shared))

    total_area_m2 = float(block_area_m2.sum()) or 1.0
    target_min_area = min(
        float(min_patch_cells) * (cell_size_m ** 2),
        total_area_m2 / 12.0,
    )
    for _ in range(4):
        changed = False
        visited = [False] * n
        for start in range(n):
            if visited[start]:
                continue
            cls_id = int(labels[start])
            q = deque([start])
            visited[start] = True
            comp: list[int] = []
            while q:
                u = q.popleft()
                comp.append(u)
                for v, _ in adj[u]:
                    if not visited[v] and int(labels[v]) == cls_id:
                        visited[v] = True
                        q.append(v)
            comp_area = float(block_area_m2[comp].sum())
            if comp_area >= target_min_area:
                continue
            comp_set = set(comp)
            border_by_cls: dict[int, float] = {}
            for u in comp:
                for v, slen in adj[u]:
                    if v not in comp_set:
                        vc = int(labels[v])
                        border_by_cls[vc] = border_by_cls.get(vc, 0.0) + slen
            if not border_by_cls:
                continue
            best_cls = max(border_by_cls.items(), key=lambda kv: kv[1])[0]
            if best_cls != cls_id:
                for u in comp:
                    labels[u] = best_cls
                changed = True
        if not changed:
            break

    # Area-dominant global baseline.
    area_by_cls = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    for i in range(n):
        area_by_cls[int(labels[i])] += block_area_m2[i]
    baseline_id = int(np.argmax(area_by_cls))
    baseline = CLASS_NAMES[baseline_id]
    class_shares = {
        CLASS_NAMES[i]: round(float(area_by_cls[i]) / total_area_m2, 4)
        for i in range(len(CLASS_NAMES))
    }

    # Merge contiguous same-class non-baseline blocks into natural-shaped polygons.
    simplify_tol = max(1.0, 18.0 / max(0.1, proj.meters_per_tile))
    min_poly_area = 0.5 * (cell_tiles ** 2)
    out_zones: list[dict] = []
    class_counters: Counter[str] = Counter()
    baseline_restore = {key: getattr(PRESETS[baseline], key) for key in _PRESET_KNOBS}
    baseline_union = unary_union([blocks[i] for i in range(n) if int(labels[i]) == baseline_id])

    def _emit_poly(poly: Polygon, cls_name: str, diff_settings: dict) -> None:
        if not poly.is_valid:
            poly = poly.buffer(0)
        # Remove hairline spikes / zero-width slivers created by unioning adjacent blocks.
        cleaned = poly.buffer(-0.5).buffer(0.5)
        if cleaned.is_empty:
            cleaned = poly
        for part in parts(cleaned):
            if part.area < min_poly_area:
                continue
            simp = part.simplify(simplify_tol, preserve_topology=True)
            for sp in parts(simp):
                if sp.area < min_poly_area:
                    continue
                ring = _ring_to_wgs84(proj, sp.exterior.coords)
                if len(ring) < 3:
                    continue
                wgs = Polygon(ring)
                if not wgs.is_valid:
                    mended = parts(wgs.buffer(0))
                    if not mended:
                        continue
                    wgs = max(mended, key=lambda q: q.area)
                    ring = [[round(float(x), 6), round(float(y), 6)]
                            for x, y in list(wgs.exterior.coords)[:-1]]
                    if len(ring) < 3:
                        continue
                class_counters[cls_name] += 1
                label = CLASS_LABELS.get(cls_name, cls_name.title())
                out_zones.append({
                    "name": f"Auto: {label} {class_counters[cls_name]}",
                    "ring": ring,
                    "settings": dict(diff_settings),
                    zones.SOURCE_KEY: "auto",
                    zones.PRESET_KEY: cls_name,
                })

    for cls_id in range(len(CLASS_NAMES)):
        if cls_id == baseline_id:
            continue
        cls_blocks = [blocks[i] for i in range(n) if int(labels[i]) == cls_id]
        if not cls_blocks:
            continue
        cls_name = CLASS_NAMES[cls_id]
        diff = _preset_diff_settings(cls_name, baseline)
        if not diff:
            continue
        merged = unary_union(cls_blocks)
        for part in parts(merged):
            _emit_poly(Polygon(part.exterior), cls_name, diff)
            for hole in part.interiors:
                hole_poly = Polygon(hole)
                if hole_poly.area * m2_per_tile2 < target_min_area * 0.8:
                    continue
                if (not baseline_union.is_empty
                        and baseline_union.contains(hole_poly.representative_point())):
                    _emit_poly(hole_poly, baseline, baseline_restore)

    return ClassificationResult(
        baseline=baseline,
        zones=zones.clean(out_zones),
        class_shares=class_shares,
        grid_shape=(n, 1),
        cell_size_m=cell_size_m,
        used_worldcover=has_wc,
    )


def classify_features(
    features: Sequence[osm.OSMFeature],
    proj: Projector,
    *,
    shape: dict | None = None,
    worldcover_grid: np.ndarray | None = None,
    cell_size_m: float = 300.0,
    min_patch_cells: int = 4,
    smooth_passes: int = 1,
    partition_mode: str = "natural",
) -> ClassificationResult:
    """Classify a map's features into a global baseline preset and override zones.

    When `partition_mode="natural"` (default), partitions the selection along
    real OSM major roads, waterways, and railways so zone borders follow actual
    streets and natural boundaries, falling back to the metric analysis grid
    when no linear barriers are present.
    """
    cell_size_m = max(75.0, min(1200.0, float(cell_size_m)))
    cell_tiles = max(1.0, cell_size_m / max(0.1, proj.meters_per_tile))
    clip_poly = _clip_polygon(proj, shape)

    if partition_mode == "natural":
        blocks = _build_natural_blocks(features, proj, clip_poly, cell_tiles)
        if blocks is not None:
            return _classify_natural_blocks(
                blocks, features, proj, cell_tiles,
                worldcover_grid, min_patch_cells, cell_size_m,
            )

    gw = max(1, int(math.ceil(proj.width / cell_tiles)))
    gh = max(1, int(math.ceil(proj.height / cell_tiles)))

    active = _active_cell_mask(proj, gw, gh, cell_tiles, clip_poly)
    cell_feats = _extract_cell_features(
        features, proj, gw, gh, cell_tiles, worldcover_grid=worldcover_grid
    )
    raw_grid = _classify_grid(cell_feats)
    smoothed = _majority_smooth(raw_grid, active, passes=smooth_passes)

    active_count = int(active.sum())
    effective_min_patch = min(int(min_patch_cells), max(1, active_count // 16))
    cleaned_grid = _absorb_small_patches(smoothed, active, effective_min_patch)

    # Global baseline: area-dominant class among active cells.
    active_vals = cleaned_grid[active]
    counts = np.bincount(active_vals, minlength=len(CLASS_NAMES))
    total = int(counts.sum()) or 1
    baseline_id = int(np.argmax(counts))
    baseline = CLASS_NAMES[baseline_id]
    class_shares = {
        CLASS_NAMES[i]: round(float(counts[i]) / total, 4)
        for i in range(len(CLASS_NAMES))
    }

    auto_zones = _polygonize_zones(
        cleaned_grid, active, baseline_id, proj, cell_tiles, effective_min_patch,
        clip_poly=clip_poly,
    )

    return ClassificationResult(
        baseline=baseline,
        zones=auto_zones,
        class_shares=class_shares,
        grid_shape=(gh, gw),
        cell_size_m=cell_size_m,
        used_worldcover=bool(cell_feats["has_worldcover"]),
    )


def _load_cached_worldcover(proj: Projector, gw: int, gh: int) -> np.ndarray | None:
    """Read cached ESA WorldCover tiles on disk for `proj`'s extent, with zero network calls."""
    try:
        from knoxdata.worldcover import WorldCover
        wc = WorldCover()
        extent = proj.latlon_bbox()
        if not wc.available(extent) or not wc.cached(extent):
            return None
        # Sample at 2x analysis grid resolution (capped) for fast, accurate cell fractions.
        sample_w = min(2048, max(gw, gw * 2))
        sample_h = min(2048, max(gh, gh * 2))
        return wc.rasterise(extent, sample_w, sample_h)
    except Exception:  # noqa: BLE001 - WorldCover is strictly optional
        return None


def _load_map_osm(map_dir: str, map_name: str, info: dict) -> list[osm.OSMFeature]:
    """Load cached OSM features from disk for an existing map, with zero network calls."""
    box_info = info.get("bbox") or {}
    if not box_info:
        raise ValueError("Map info has no bounding box.")
    raw_bbox = (
        float(box_info["south"]), float(box_info["west"]),
        float(box_info["north"]), float(box_info["east"]),
    )
    osm_bbox = tuple(float(v) for v in info["osm_bbox"]) if info.get("osm_bbox") else raw_bbox

    candidates: list[str] = []
    if info.get("osm_cache"):
        candidates.append(os.path.join(map_dir, str(info["osm_cache"])))
    candidates.append(osm.cache_path(map_dir, f"{map_name}_turned"))
    candidates.append(osm.cache_path(map_dir, map_name))

    seen: set[str] = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        # filters=None accepts any cached extract already on disk without re-fetching.
        feats = osm.load_cache(path, osm_bbox, filters=None)
        if feats is None and osm_bbox != raw_bbox:
            feats = osm.load_cache(path, raw_bbox, filters=None)
        if feats is not None:
            return feats

    raise FileNotFoundError(
        f"No cached OSM extract found for '{map_name}' in {map_dir}."
    )


def _apply_baseline_to_settings(current: Settings, baseline: str) -> tuple[Settings, list[str]]:
    """Update preset-controlled knobs in `current` to match `PRESETS[baseline]`."""
    target = PRESETS[baseline]
    updates: dict = {}
    changed_keys: list[str] = []
    for key in _PRESET_KNOBS:
        new_val = getattr(target, key)
        if getattr(current, key) != new_val:
            updates[key] = new_val
            changed_keys.append(key)
    if not updates:
        return current, []
    return replace(current, **updates), changed_keys


def classify_map_dir(
    map_dir: str,
    map_name: str | None = None,
    *,
    cell_size_m: float = 300.0,
    min_patch_cells: int = 4,
    save: bool = True,
    apply_baseline: bool = False,
) -> dict:
    """Run incremental spatial classification on an existing generated map directory.

    Reuses cached OSM extracts and cached ESA WorldCover tiles on disk (zero
    network calls). When `save=True`, replaces previous `"source": "auto"`
    zones in `<map_name>_zones.json` while preserving all manually drawn zones,
    and invalidates only the affected downstream pipeline stages in
    `knoxmap_map.json`.
    """
    map_dir = os.path.abspath(map_dir)
    if not map_name:
        map_name = os.path.basename(map_dir)

    info_path = os.path.join(map_dir, f"{map_name}_info.json")
    info = knoxfiles.read(info_path, "the map info")
    if not isinstance(info, dict) or not info.get("bbox"):
        raise FileNotFoundError(f"Map metadata not found or incomplete: {info_path}")

    box_info = info["bbox"]
    south = float(box_info["south"])
    west = float(box_info["west"])
    north = float(box_info["north"])
    east = float(box_info["east"])
    meters_per_tile = float(info.get("meters_per_tile") or 1.0)
    rotation = float(info.get("rotation") or 0.0)
    proj = Projector.build(south, west, north, east, meters_per_tile, rotation)

    features = _load_map_osm(map_dir, map_name, info)

    # Load saved settings to honour include_proposed_roads and detect baseline changes.
    settings_path = os.path.join(map_dir, "settings.json")
    raw_settings = knoxfiles.read(settings_path, "the map settings", default={})
    current_settings = Settings.from_dict(raw_settings if isinstance(raw_settings, dict) else {})
    features = osm.proposed_roads(features, current_settings.include_proposed_roads)

    cell_tiles = max(1.0, float(cell_size_m) / max(0.1, meters_per_tile))
    gw = max(1, int(math.ceil(proj.width / cell_tiles)))
    gh = max(1, int(math.ceil(proj.height / cell_tiles)))
    wc_grid = _load_cached_worldcover(proj, gw, gh)

    result = classify_features(
        features, proj,
        shape=info.get("shape"),
        worldcover_grid=wc_grid,
        cell_size_m=cell_size_m,
        min_patch_cells=min_patch_cells,
    )

    existing = zones.load(map_dir, map_name)
    manual_zones = [z for z in existing if z.get(zones.SOURCE_KEY) != "auto"]
    merged = manual_zones + result.zones

    baseline_applied = False
    changed_settings: list[str] = []
    from_stage = "build"

    if apply_baseline:
        updated_settings, changed_settings = _apply_baseline_to_settings(
            current_settings, result.baseline
        )
        if changed_settings:
            baseline_applied = True
            if any(k in _RENDER_PRESET_KNOBS for k in changed_settings):
                from_stage = "generate"
            if save:
                knoxfiles.write(settings_path, updated_settings.to_dict(), indent=2)

    if save:
        zones.save(map_dir, map_name, merged)
        stages_needed = mapstate.invalidate(map_dir, from_stage)
    else:
        stages_needed = list(mapstate.STAGES[mapstate.STAGES.index(from_stage):])

    return {
        "mapName": map_name,
        "baseline": result.baseline,
        "zones": merged,
        "autoCount": len(result.zones),
        "manualCount": len(manual_zones),
        "classShares": result.class_shares,
        "gridShape": list(result.grid_shape),
        "cellSizeM": result.cell_size_m,
        "usedWorldcover": result.used_worldcover,
        "baselineApplied": baseline_applied,
        "changedSettings": changed_settings,
        "stagesNeeded": stages_needed,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m knoxbuild.classify",
        description="Auto-classify neighborhood presets (City/Town/Suburb/Rural) "
                    "as editable override zones for an existing KnoxMap.",
    )
    ap.add_argument("map_dir", help="Path to an existing map folder under output/<map>/")
    ap.add_argument("--name", default=None, help="Map name (defaults to folder basename)")
    ap.add_argument("--cell-size", type=float, default=300.0,
                    help="Analysis grid cell size in metres (default: 300)")
    ap.add_argument("--min-patch", type=int, default=4,
                    help="Minimum connected cells for an override patch (default: 4)")
    ap.add_argument("--apply-baseline", action="store_true",
                    help="Also update settings.json preset knobs to the detected baseline")
    ap.add_argument("--dry-run", action="store_true",
                    help="Compute classification without writing zones or settings")
    ap.add_argument("--json", action="store_true",
                    help="Print machine-readable JSON summary")
    args = ap.parse_args(argv)

    out = classify_map_dir(
        args.map_dir,
        args.name,
        cell_size_m=args.cell_size,
        min_patch_cells=args.min_patch,
        save=not args.dry_run,
        apply_baseline=args.apply_baseline,
    )
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        shares = ", ".join(f"{k}={v * 100:.1f}%" for k, v in out["classShares"].items())
        print(f"map             : {out['mapName']}")
        print(f"baseline preset : {out['baseline']} ({shares})")
        print(f"override zones  : {out['autoCount']} auto, {out['manualCount']} manual preserved")
        print(f"worldcover used : {'yes' if out['usedWorldcover'] else 'no'}")
        print(f"stages needed   : {' -> '.join(out['stagesNeeded'])}")
        if args.dry_run:
            print("(dry run: nothing written)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
