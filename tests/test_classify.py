"""Tests for automatic neighborhood preset classification (knoxbuild/classify.py)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest

import numpy as np
from shapely.geometry import Polygon

from generator.osm import OSMFeature, save_cache
from generator.rendering.projection import Projector
from knoxbuild import classify, mapstate, zones
from knoxbuild.settings import PRESETS, Settings


def _make_rect_building(proj: Projector, x0: float, y0: float, w: float, h: float,
                        tags: dict | None = None, osm_id: int = 1) -> OSMFeature:
    """Create an OSMFeature building rectangle from tile coordinates."""
    corners_px = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h), (x0, y0)]
    geom = [proj.to_latlon(px, py) for px, py in corners_px]
    base_tags = {"building": "yes"}
    if tags:
        base_tags.update(tags)
    return OSMFeature(osm_id=osm_id, kind="way", tags=base_tags, geometry=geom)


def _make_road(proj: Projector, pts_px: list[tuple[float, float]],
               highway: str = "residential", osm_id: int = 1000) -> OSMFeature:
    geom = [proj.to_latlon(px, py) for px, py in pts_px]
    return OSMFeature(osm_id=osm_id, kind="way",
                      tags={"highway": highway}, geometry=geom)


def _populate_city_cell(proj: Projector, cell_x: int, cell_y: int, cell_tiles: int,
                        oid_start: int) -> list[OSMFeature]:
    """Dense tall commercial/apartment blocks + dense grid streets -> city."""
    feats: list[OSMFeature] = []
    ox, oy = cell_x * cell_tiles, cell_y * cell_tiles
    oid = oid_start
    # 5x5 grid of large 34x34m buildings (~32% BAR), 5-storey, half commercial
    step = cell_tiles / 5.0
    for r in range(5):
        for c in range(5):
            bx = ox + c * step + 8
            by = oy + r * step + 8
            is_comm = (r + c) % 2 == 0
            tags = {
                "building": "commercial" if is_comm else "apartments",
                "building:levels": "5",
            }
            if is_comm:
                tags["shop"] = "convenience"
            feats.append(_make_rect_building(proj, bx, by, 34, 34, tags=tags, osm_id=oid))
            oid += 1
    # Dense 4x4 street grid inside the cell
    for i in range(1, 5):
        pos = i * step
        feats.append(_make_road(proj, [(ox, oy + pos), (ox + cell_tiles, oy + pos)],
                                highway="secondary", osm_id=oid))
        oid += 1
        feats.append(_make_road(proj, [(ox + pos, oy), (ox + pos, oy + cell_tiles)],
                                highway="secondary", osm_id=oid))
        oid += 1
    return feats


def _populate_suburb_cell(proj: Projector, cell_x: int, cell_y: int, cell_tiles: int,
                          oid_start: int) -> list[OSMFeature]:
    """Detached low-rise houses + cul-de-sacs -> suburb."""
    feats: list[OSMFeature] = []
    ox, oy = cell_x * cell_tiles, cell_y * cell_tiles
    oid = oid_start
    # 4x4 grid of modest 16x16m single-storey houses (~4.5% BAR)
    step = cell_tiles / 4.0
    for r in range(4):
        for c in range(4):
            bx = ox + c * step + 20
            by = oy + r * step + 20
            feats.append(_make_rect_building(
                proj, bx, by, 16, 16,
                tags={"building": "house", "building:levels": "1"},
                osm_id=oid,
            ))
            oid += 1
    # One collector road with two dead-end cul-de-sacs
    mid_y = oy + cell_tiles / 2.0
    feats.append(_make_road(proj, [(ox, mid_y), (ox + cell_tiles, mid_y)],
                            highway="residential", osm_id=oid))
    oid += 1
    feats.append(_make_road(proj, [(ox + 100, mid_y), (ox + 100, oy + 50)],
                            highway="residential", osm_id=oid))
    oid += 1
    feats.append(_make_road(proj, [(ox + 200, mid_y), (ox + 200, oy + cell_tiles - 50)],
                            highway="residential", osm_id=oid))
    return feats


def _populate_town_cell(proj: Projector, cell_x: int, cell_y: int, cell_tiles: int,
                        oid_start: int) -> list[OSMFeature]:
    """Medium-density mixed-use town with grid streets -> town."""
    feats: list[OSMFeature] = []
    ox, oy = cell_x * cell_tiles, cell_y * cell_tiles
    oid = oid_start
    # 5x5 grid of 22x22m buildings (~13.4% BAR), 2-3 storeys, ~35% commercial
    step = cell_tiles / 5.0
    for r in range(5):
        for c in range(5):
            bx = ox + c * step + 12
            by = oy + r * step + 12
            is_comm = (r * 5 + c) % 3 == 0
            tags = {
                "building": "retail" if is_comm else "yes",
                "building:levels": "2",
            }
            if is_comm:
                tags["shop"] = "bakery"
            feats.append(_make_rect_building(proj, bx, by, 22, 22, tags=tags, osm_id=oid))
            oid += 1
    for i in range(1, 4):
        pos = i * (cell_tiles / 4.0)
        feats.append(_make_road(proj, [(ox, oy + pos), (ox + cell_tiles, oy + pos)],
                                highway="residential", osm_id=oid))
        oid += 1
        feats.append(_make_road(proj, [(ox + pos, oy), (ox + pos, oy + cell_tiles)],
                                highway="residential", osm_id=oid))
        oid += 1
    return feats


def _build_multi_zone_scene(rotation: float = 0.0):
    """Create a 9x9 cell (2700m x 2700m) synthetic map with:
      - rural outskirts (majority -> expected baseline)
      - 3x3 city core in the top-left (cells 1..3, 1..3)
      - 3x3 suburb patch in the bottom-right (cells 5..7, 5..7)
      - 1 isolated lone city cell at (7, 1) to test noise removal
    """
    # ~2.7 km box around (40.0, -75.0)
    south, west, north, east = 40.0, -75.0, 40.023, -74.969
    proj = Projector.build(south, west, north, east, meters_per_tile=1.0, rotation=rotation)
    feats: list[OSMFeature] = []
    oid = 1
    # 3x3 city core
    for cy in range(1, 4):
        for cx in range(1, 4):
            feats.extend(_populate_city_cell(proj, cx, cy, 300, oid))
            oid += 200
    # 3x3 suburb patch
    for cy in range(5, 8):
        for cx in range(5, 8):
            feats.extend(_populate_suburb_cell(proj, cx, cy, 300, oid))
            oid += 200
    # Lone 1-cell city noise in rural area (should be smoothed away!)
    feats.extend(_populate_city_cell(proj, 7, 1, 300, oid))
    return proj, feats, (south, west, north, east)


class ZoneMetadataPreservation(unittest.TestCase):
    def test_clean_preserves_source_and_preset(self):
        raw = [{
            "name": "Auto: City 1",
            "ring": [[0, 0], [1, 0], [1, 1], [0, 1]],
            "settings": {"max_levels": 6, "spawn_density": 14},
            "source": "auto",
            "preset": "city",
        }]
        kept = zones.clean(raw)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["source"], "auto")
        self.assertEqual(kept[0]["preset"], "city")

    def test_clean_ignores_invalid_preset_and_non_string_source(self):
        raw = [{
            "name": "Manual",
            "ring": [[0, 0], [1, 0], [1, 1], [0, 1]],
            "settings": {"max_levels": 4},
            "source": 123,
            "preset": "megalopolis",
        }]
        kept = zones.clean(raw)
        self.assertNotIn("source", kept[0])
        self.assertNotIn("preset", kept[0])


class SpatialClassifier(unittest.TestCase):
    def test_multi_zone_classification_and_noise_filtering(self):
        proj, feats, _bbox = _build_multi_zone_scene(rotation=0.0)
        result = classify.classify_features(feats, proj, cell_size_m=300.0, min_patch_cells=4)

        self.assertEqual(result.baseline, "rural")
        presets_emitted = {z["preset"] for z in result.zones}
        self.assertIn("city", presets_emitted)
        self.assertIn("suburb", presets_emitted)

        # Every emitted polygon is valid, has >= 4 ring coords, and is tagged auto.
        for z in result.zones:
            self.assertEqual(z["source"], "auto")
            poly = Polygon(z["ring"])
            self.assertTrue(poly.is_valid)
            self.assertGreater(poly.area, 0.0)
            # Only OVERRIDABLE keys allowed
            self.assertTrue(set(z["settings"]).issubset(set(zones.OVERRIDABLE)))

        # Verify Zoning resolves the right preset inside each patch and NOT on the lone noise cell
        base_settings = PRESETS[result.baseline]
        zoning = zones.Zoning.build(result.zones, proj, base_settings)
        # Center of city core (cell 2, 2 -> tile 750, 750)
        city_here = zoning.settings_at(750, 750)
        self.assertEqual(city_here.max_levels, PRESETS["city"].max_levels)
        self.assertEqual(city_here.spawn_density, PRESETS["city"].spawn_density)
        # Center of suburb patch (cell 6, 6 -> tile 1950, 1950)
        suburb_here = zoning.settings_at(1950, 1950)
        self.assertAlmostEqual(suburb_here.apartment_chance, PRESETS["suburb"].apartment_chance)
        self.assertAlmostEqual(suburb_here.parking_density, PRESETS["suburb"].parking_density)
        # Lone noise cell (cell 7, 1 -> tile 2250, 450) was smoothed away -> baseline rural
        noise_here = zoning.settings_at(2250, 450)
        self.assertEqual(noise_here.spawn_density, PRESETS["rural"].spawn_density)

    def test_rotated_map_round_trips_through_zoning(self):
        # Larger box so both 3x3 patches sit comfortably inside the drawn bbox
        # even after rotating the canvas 30 degrees.
        south, west, north, east = 40.0, -75.0, 40.036, -74.955
        proj = Projector.build(south, west, north, east, meters_per_tile=1.0, rotation=30.0)
        mid_cx = (proj.width // 300) // 2
        mid_cy = (proj.height // 300) // 2
        feats: list[OSMFeature] = []
        oid = 1
        # 3x3 city core centered near (mid_cx - 2, mid_cy - 2)
        for cy in range(mid_cy - 3, mid_cy):
            for cx in range(mid_cx - 3, mid_cx):
                feats.extend(_populate_city_cell(proj, cx, cy, 300, oid))
                oid += 200
        # 3x3 suburb patch centered near (mid_cx + 2, mid_cy + 2)
        for cy in range(mid_cy + 1, mid_cy + 4):
            for cx in range(mid_cx + 1, mid_cx + 4):
                feats.extend(_populate_suburb_cell(proj, cx, cy, 300, oid))
                oid += 200
        result = classify.classify_features(feats, proj, cell_size_m=300.0, min_patch_cells=4)
        self.assertEqual(result.baseline, "rural")
        zoning = zones.Zoning.build(result.zones, proj, PRESETS[result.baseline])
        city_px = ((mid_cx - 2) + 0.5) * 300.0
        city_py = ((mid_cy - 2) + 0.5) * 300.0
        sub_px = ((mid_cx + 2) + 0.5) * 300.0
        sub_py = ((mid_cy + 2) + 0.5) * 300.0
        self.assertEqual(zoning.settings_at(city_px, city_py).spawn_density,
                         PRESETS["city"].spawn_density)
        self.assertAlmostEqual(
            zoning.settings_at(sub_px, sub_py).apartment_chance,
            PRESETS["suburb"].apartment_chance,
        )

    def test_worldcover_raster_fallback_prevents_unmapped_rural_collapse(self):
        # Empty OSM features, but WorldCover built-up (class 50) covers a 3x3 block
        south, west, north, east = 40.0, -75.0, 40.023, -74.969
        proj = Projector.build(south, west, north, east, meters_per_tile=1.0)
        gh = max(1, int(np.ceil(proj.height / 300.0)))
        gw = max(1, int(np.ceil(proj.width / 300.0)))
        # Fill with grassland (30), and put a 3x3 built-up (50) block in the middle
        wc = np.full((gh * 2, gw * 2), 30, dtype=np.uint8)
        wc[2:8, 2:8] = 50  # covers cells (1..3, 1..3) with 100% Built-up

        result = classify.classify_features([], proj, worldcover_grid=wc,
                                            cell_size_m=300.0, min_patch_cells=4)
        self.assertEqual(result.baseline, "rural")
        self.assertTrue(len(result.zones) >= 1)
        self.assertTrue(any(z["preset"] in ("city", "town", "suburb") for z in result.zones))

    def test_worldcover_rotated_map_aligns_to_true_latlon(self):
        # On a 40-degree rotated map, a north-up WorldCover built-up patch at a
        # known (lat, lon) in the NE quadrant must produce a zone covering that
        # exact (lat, lon), not rotated away by 40 degrees.
        south, west, north, east = 40.0, -75.0, 40.036, -74.955
        proj = Projector.build(south, west, north, east, meters_per_tile=1.0, rotation=-40.0)
        ext_s, ext_w, ext_n, ext_e = proj.latlon_bbox()
        wc_h, wc_w = 120, 120
        wc = np.full((wc_h, wc_w), 30, dtype=np.uint8)
        # Put a ~1.2 km x 1.2 km built-up patch around (40.026, -74.968) inside bbox
        t_lat, t_lon = 40.026, -74.968
        lats = np.linspace(ext_n, ext_s, wc_h)
        lons = np.linspace(ext_w, ext_e, wc_w)
        patch = (np.abs(lats[:, None] - t_lat) <= 0.006) & (np.abs(lons[None, :] - t_lon) <= 0.007)
        wc[patch] = 50

        result = classify.classify_features([], proj, worldcover_grid=wc,
                                            cell_size_m=300.0, min_patch_cells=4)
        self.assertEqual(result.baseline, "rural")
        zoning = zones.Zoning.build(result.zones, proj, PRESETS[result.baseline])
        tx, ty = proj.to_px(t_lat, t_lon)
        self.assertNotEqual(zoning.settings_at(tx, ty).spawn_density,
                            PRESETS["rural"].spawn_density)

    def test_rotated_map_clips_zones_to_drawn_bbox(self):
        south, west, north, east = 40.0, -75.0, 40.023, -74.969
        proj = Projector.build(south, west, north, east, meters_per_tile=1.0, rotation=-43.0)
        # Fill entire rotated WorldCover extent with built-up except a corner
        wc = np.full((80, 80), 50, dtype=np.uint8)
        wc[:20, :20] = 30
        result = classify.classify_features([], proj, worldcover_grid=wc,
                                            cell_size_m=300.0, min_patch_cells=4)
        # Every emitted zone vertex should stay close to the drawn bbox (within 1 cell margin)
        lat_margin = 0.004
        lon_margin = 0.005
        for z in result.zones:
            for lon, lat in z["ring"]:
                self.assertGreaterEqual(lat, south - lat_margin)
                self.assertLessEqual(lat, north + lat_margin)
                self.assertGreaterEqual(lon, west - lon_margin)
                self.assertLessEqual(lon, east + lon_margin)

    def test_town_class_distinguished_from_suburb(self):
        south, west, north, east = 40.0, -75.0, 40.023, -74.969
        proj = Projector.build(south, west, north, east, meters_per_tile=1.0)
        feats: list[OSMFeature] = []
        oid = 1
        for cy in range(1, 4):
            for cx in range(1, 4):
                feats.extend(_populate_town_cell(proj, cx, cy, 300, oid))
                oid += 200
        result = classify.classify_features(feats, proj, cell_size_m=300.0, min_patch_cells=4)
        self.assertEqual(result.baseline, "rural")
        self.assertIn("town", {z["preset"] for z in result.zones})

    def test_natural_boundary_follows_diagonal_arterial_and_river(self):
        # A diagonal primary road slices a 2400x2400 m map from SW to NE.
        # NW of the road is dense city; SE of the road is rural.
        # The resulting city override polygon should follow the diagonal road
        # rather than forming a right-angled staircase.
        south, west, north, east = 40.0, -75.0, 40.021, -74.972
        proj = Projector.build(south, west, north, east, meters_per_tile=1.0)
        feats: list[OSMFeature] = []
        oid = 1
        # Diagonal arterial road from bottom-left to top-right across the bbox
        w, h = proj.width, proj.height
        feats.append(_make_road(
            proj, [(0.0, h), (w, 0.0)], highway="primary", osm_id=oid
        ))
        oid += 1
        # Populate dense city buildings strictly NW of the diagonal road (x + y < w - 50)
        for gx in range(60, w - 60, 80):
            for gy in range(60, h - 60, 80):
                if gx + gy < min(w, h) - 60:
                    feats.append(_make_rect_building(
                        proj, gx, gy, 52, 52,
                        tags={"building": "commercial", "building:levels": "5",
                              "shop": "department_store"},
                        osm_id=oid,
                    ))
                    oid += 1

        result = classify.classify_features(feats, proj, cell_size_m=300.0, min_patch_cells=2)
        city_zones = [z for z in result.zones if z["preset"] == "city"]
        self.assertGreaterEqual(len(city_zones), 1)
        # Check that at least one edge of the city polygon runs diagonally (not axis-aligned)
        has_diagonal_edge = False
        for z in city_zones:
            pts = [proj.to_px(lat, lon) for lon, lat in z["ring"]]
            for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
                dx, dy = abs(x1 - x0), abs(y1 - y0)
                seg_len = (dx * dx + dy * dy) ** 0.5
                if seg_len > 200.0 and dx > 50.0 and dy > 50.0:
                    has_diagonal_edge = True
                    break
        self.assertTrue(has_diagonal_edge, "Expected city zone boundary to follow diagonal road")

    def test_sparse_osm_buildings_city_center_classified_by_poi_density_not_suburb(self):
        # Replicates partially-mapped OSM regions (e.g. Moreno, Buenos Aires):
        # - Entire area is 85% WorldCover built-up (suburbs + city center).
        # - Suburbs have 0 OSM buildings and 0 POIs -> must be 'suburb' (NOT 'city').
        # - City center has sparse OSM buildings (bar ~ 0.02-0.03) but dense
        #   commercial POIs (> 300/km2) -> must be 'city' (NOT demoted to 'suburb').
        south, west, north, east = 40.0, -75.0, 40.023, -74.969
        proj = Projector.build(south, west, north, east, meters_per_tile=1.0)
        wc = np.full((60, 60), 50, dtype=np.uint8)  # 100% WorldCover built-up

        feats: list[OSMFeature] = []
        oid = 1
        # Put a 3x3 city center (cells 3..5, 3..5 -> tiles 900..1800) with only
        # 2 small buildings per cell (bar ~ 0.015) + 35 shops/POIs per cell (~390/km2)
        for cy in range(3, 6):
            for cx in range(3, 6):
                ox, oy = cx * 300, cy * 300
                feats.append(_make_rect_building(proj, ox + 30, oy + 30, 25, 25, osm_id=oid))
                oid += 1
                feats.append(_make_rect_building(proj, ox + 180, oy + 180, 25, 25, osm_id=oid))
                oid += 1
                for k in range(35):
                    px = ox + 20 + (k % 7) * 38
                    py = oy + 20 + (k // 7) * 52
                    lat, lon = proj.to_latlon(px, py)
                    feats.append(OSMFeature(
                        osm_id=oid, kind="node",
                        tags={"shop": "convenience", "name": f"Shop {oid}"},
                        geometry=[(lat, lon)],
                    ))
                    oid += 1

        result = classify.classify_features(
            feats, proj, worldcover_grid=wc, cell_size_m=300.0, min_patch_cells=4
        )
        self.assertEqual(result.baseline, "suburb")
        zoning = zones.Zoning.build(result.zones, proj, PRESETS[result.baseline])
        # Center of city core (tile 1350, 1350) -> city
        self.assertEqual(zoning.settings_at(1350, 1350).spawn_density,
                         PRESETS["city"].spawn_density)
        # Unmapped built-up suburb (tile 450, 450) -> suburb baseline
        self.assertEqual(zoning.settings_at(450, 450).spawn_density,
                         PRESETS["suburb"].spawn_density)


class IncrementalMapClassification(unittest.TestCase):
    def _create_built_map(self, root: str, name: str = "test_town"):
        map_dir = os.path.join(root, name)
        os.makedirs(map_dir, exist_ok=True)
        proj, feats, bbox = _build_multi_zone_scene(rotation=0.0)
        cache_file = os.path.join(map_dir, f"{name}_osm.json.gz")
        save_cache(cache_file, bbox, feats)
        info = {
            "map_name": name,
            "bbox": {"south": bbox[0], "west": bbox[1], "north": bbox[2], "east": bbox[3]},
            "rotation": 0.0,
            "osm_cache": os.path.basename(cache_file),
            "osm_bbox": list(bbox),
            "meters_per_tile": 1.0,
            "width_tiles": proj.width,
            "height_tiles": proj.height,
            "cells_x": proj.width // 300,
            "cells_y": proj.height // 300,
        }
        with open(os.path.join(map_dir, f"{name}_info.json"), "w", encoding="utf-8") as f:
            json.dump(info, f)
        with open(os.path.join(map_dir, "settings.json"), "w", encoding="utf-8") as f:
            json.dump(PRESETS["rural"].to_dict(), f)
        # Stamp generate -> build -> compile as already done
        mapstate.stamp(map_dir, "generate", version="1.8.7.4")
        mapstate.stamp(map_dir, "build", version="1.8.7.4")
        mapstate.stamp(map_dir, "compile", version="1.8.7.4")
        return map_dir, name

    def test_preserves_manual_zones_replaces_auto_and_skips_generate(self):
        with tempfile.TemporaryDirectory() as tmp:
            map_dir, name = self._create_built_map(tmp)
            # Seed one manual zone and one stale auto zone
            manual_zone = {
                "name": "My Hand-Drawn Estate",
                "ring": [[-74.99, 40.005], [-74.985, 40.005],
                         [-74.985, 40.01], [-74.99, 40.01]],
                "settings": {"max_levels": 12},
                "wall_style": "brick",
            }
            stale_auto = {
                "name": "Auto: Old Zone",
                "ring": [[-74.99, 40.001], [-74.988, 40.001],
                         [-74.988, 40.003], [-74.99, 40.003]],
                "settings": {"spawn_density": 2},
                "source": "auto",
                "preset": "rural",
            }
            zones.save(map_dir, name, [manual_zone, stale_auto])

            out = classify.classify_map_dir(map_dir, name, save=True, apply_baseline=False)

            saved = zones.load(map_dir, name)
            names = [z["name"] for z in saved]
            self.assertIn("My Hand-Drawn Estate", names)
            self.assertNotIn("Auto: Old Zone", names)
            self.assertEqual(out["manualCount"], 1)
            self.assertGreaterEqual(out["autoCount"], 2)

            # Generate stage must stay stamped; build & compile must be invalidated!
            stages = mapstate.read(map_dir).get("stages", {})
            self.assertIn("generate", stages)
            self.assertNotIn("build", stages)
            self.assertNotIn("compile", stages)
            self.assertEqual(out["stagesNeeded"], ["build", "compile", "install"])

    def test_apply_baseline_changing_tree_density_marks_generate_needed(self):
        with tempfile.TemporaryDirectory() as tmp:
            map_dir, name = self._create_built_map(tmp)
            # Start map with 'city' settings (tree_density=0.6) while scene baseline is 'rural' (2.0)
            with open(os.path.join(map_dir, "settings.json"), "w", encoding="utf-8") as f:
                json.dump(PRESETS["city"].to_dict(), f)

            out = classify.classify_map_dir(map_dir, name, save=True, apply_baseline=True)
            self.assertEqual(out["baseline"], "rural")
            self.assertTrue(out["baselineApplied"])
            self.assertIn("generate", out["stagesNeeded"])

            # Verify settings.json was updated to rural baseline
            with open(os.path.join(map_dir, "settings.json"), encoding="utf-8") as f:
                updated = Settings.from_dict(json.load(f))
            self.assertEqual(updated.tree_density, PRESETS["rural"].tree_density)
            self.assertEqual(updated.spawn_density, PRESETS["rural"].spawn_density)

    def test_cli_dry_run_does_not_modify_zones(self):
        with tempfile.TemporaryDirectory() as tmp:
            map_dir, name = self._create_built_map(tmp)
            rc = classify.main([map_dir, "--dry-run", "--json"])
            self.assertEqual(rc, 0)
            self.assertFalse(os.path.exists(os.path.join(map_dir, f"{name}_zones.json")))

    def test_flask_api_classify_endpoint(self):
        from pathlib import Path
        from unittest.mock import patch
        import app as knox_app

        with tempfile.TemporaryDirectory() as tmp:
            map_dir, name = self._create_built_map(tmp)
            client = knox_app.app.test_client()
            with patch("web.zones._map_dir", return_value=Path(map_dir)):
                res = client.post(f"/api/zones/{name}/classify",
                                  json={"applyBaseline": False})
                self.assertEqual(res.status_code, 200)
                body = res.get_json()
                self.assertEqual(body["baseline"], "rural")
                self.assertGreaterEqual(body["autoCount"], 2)
                self.assertEqual(body["stagesNeeded"], ["build", "compile", "install"])

                bad = client.post(f"/api/zones/{name}/classify",
                                  json={"cellSizeM": "not-a-number"})
                self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
