"""OpenStreetMap layers via Overpass: lakes, nalas/rivers, green cover, built-up land use, major roads."""
from __future__ import annotations

import json

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, Polygon, mapping
from shapely.ops import polygonize, unary_union

from ml import config as C
from ml.pipeline.boundaries import city_bbox, load_wards
from ml.pipeline.http import post_overpass

CACHE = C.OSM_DIR / "_cache"
WATER = C.OSM_DIR / "water_bodies.geojson"
WATERWAYS = C.OSM_DIR / "waterways.geojson"
GREEN = C.OSM_DIR / "green_areas.geojson"
BUILTUP = C.OSM_DIR / "built_up_areas.geojson"
ROADS = C.OSM_DIR / "roads.geojson"


def _bbox_str() -> str:
    s, w, n, e = city_bbox(0.03)
    return f"{s:.4f},{w:.4f},{n:.4f},{e:.4f}"


def _elements_to_gdf(data: dict, want: str) -> gpd.GeoDataFrame:
    """Convert Overpass `out geom` JSON into shapely geometries.

    want="area" -> polygons (closed ways + multipolygon relations), want="line" -> linestrings.
    """
    geoms, names, kinds = [], [], []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        name = tags.get("name:en") or tags.get("name") or ""
        kind = tags.get("waterway") or tags.get("natural") or tags.get("landuse") or tags.get("leisure") or ""
        if el["type"] == "way" and "geometry" in el:
            coords = [(p["lon"], p["lat"]) for p in el["geometry"]]
            if len(coords) < 2:
                continue
            if want == "area":
                if len(coords) >= 4 and coords[0] == coords[-1]:
                    geom = Polygon(coords)
                else:
                    continue
            else:
                geom = LineString(coords)
        elif el["type"] == "relation" and want == "area":
            outers = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
                      for m in el.get("members", []) if m.get("role") in ("outer", "") and m.get("geometry")]
            inners = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
                      for m in el.get("members", []) if m.get("role") == "inner" and m.get("geometry")]
            polys = list(polygonize(unary_union(outers))) if outers else []
            if not polys:
                continue
            geom = unary_union(polys)
            if inners:
                holes = list(polygonize(unary_union(inners)))
                if holes:
                    geom = geom.difference(unary_union(holes))
        else:
            continue
        if not geom.is_valid:
            geom = geom.buffer(0)
        if geom.is_empty:
            continue
        geoms.append(geom)
        names.append(name)
        kinds.append(kind)
    return gpd.GeoDataFrame({"name": names, "kind": kinds}, geometry=geoms, crs=C.CRS_WGS84)


def fetch_layers(force: bool = False) -> None:
    bbox = _bbox_str()
    failed: list[str] = []
    layers = {
        WATER: ("area", f"""
[out:json][timeout:240];
(
  way["natural"="water"]({bbox});
  relation["natural"="water"]({bbox});
  way["landuse"="reservoir"]({bbox});
  way["water"~"lake|reservoir|pond|basin"]({bbox});
);
out geom;"""),
        WATERWAYS: ("line", f"""
[out:json][timeout:240];
(
  way["waterway"~"^(river|stream|canal|drain|ditch)$"]({bbox});
);
out geom;"""),
        BUILTUP: ("area", f"""
[out:json][timeout:240];
(
  way["landuse"~"^(residential|commercial|industrial|retail|construction|railway|garages)$"]({bbox});
  relation["landuse"~"^(residential|commercial|industrial|retail)$"]({bbox});
  way["amenity"~"^(parking|marketplace|bus_station)$"]({bbox});
);
out geom;"""),
        ROADS: ("line", f"""
[out:json][timeout:240];
(
  way["highway"~"^(motorway|trunk|primary|secondary|tertiary|motorway_link|trunk_link|primary_link|secondary_link)$"]({bbox});
);
out geom;"""),
        GREEN: ("area", f"""
[out:json][timeout:240];
(
  way["leisure"~"^(park|garden|nature_reserve)$"]({bbox});
  way["landuse"~"^(forest|grass|meadow|recreation_ground|village_green|farmland|orchard)$"]({bbox});
  way["natural"~"^(wood|scrub|grassland)$"]({bbox});
  relation["leisure"="park"]({bbox});
  relation["landuse"="forest"]({bbox});
);
out geom;"""),
    }
    for path, (want, q) in layers.items():
        if path.exists() and not force:
            print(f"  cached: {C.rel(path)}")
            continue
        print(f"  querying Overpass for {path.stem} ...")
        try:
            data = post_overpass(q, C.OVERPASS_ENDPOINTS, cache_dir=CACHE, retries=5)
        except Exception as e:  # noqa: BLE001
            failed.append(path.stem)
            print(f"  could not fetch {path.stem} yet ({e})")
            continue
        gdf = _elements_to_gdf(data, want)
        gdf.to_file(path, driver="GeoJSON")
        print(f"  saved {len(gdf)} features -> {C.rel(path)}")
    if failed:
        raise SystemExit(f"\n  Overpass servers are busy; still missing: {', '.join(failed)}.\n"
                         "  Everything else is saved. Wait 5–10 minutes and run the same command again.")


def _poly_string(geom, max_vertices: int = 180) -> str:
    """Overpass poly filter string 'lat lon lat lon ...' from a (simplified) polygon."""
    g = geom
    if g.geom_type == "MultiPolygon":
        g = max(g.geoms, key=lambda p: p.area)
    tol = 0.0001
    while len(g.exterior.coords) > max_vertices:
        g = g.simplify(tol, preserve_topology=True)
        tol *= 1.6
    return " ".join(f"{y:.5f} {x:.5f}" for x, y in g.exterior.coords[:-1])


def run(force: bool = False) -> None:
    """Five citywide queries (no per-ward queries, so busy Overpass servers are far less of a problem)."""
    C.ensure_dirs()
    fetch_layers(force)


if __name__ == "__main__":
    run()
