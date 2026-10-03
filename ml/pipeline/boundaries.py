"""GHMC ward/zone boundaries (DataMeet, sourced from OpenStreetMap admin_level 9/10)."""
from __future__ import annotations

import re

import geopandas as gpd
import requests

from ml import config as C


def download_if_missing() -> None:
    C.ensure_dirs()
    for name in ("ghmc-wards.geojson", "ghmc-zones.geojson", "ghmc-area.geojson"):
        p = C.BOUNDARIES / name
        if not p.exists():
            print(f"  downloading {name} from DataMeet ...")
            r = requests.get(f"{C.DATAMEET_BASE}/{name}", timeout=120)
            r.raise_for_status()
            p.write_bytes(r.content)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def load_wards() -> gpd.GeoDataFrame:
    """Return wards with a stable unique key. Note: OSM has two wards numbered 37."""
    download_if_missing()
    g = gpd.read_file(C.WARDS_GEOJSON)
    g = g[g.geometry.notna()].copy()
    g["ward_name_full"] = g["name"].astype(str).str.strip()
    nums = g["ward_name_full"].str.extract(r"Ward\s+(\d+)\s+(.*)")
    g["ward_no"] = nums[0].astype(int)
    g["ward_name"] = nums[1].str.strip()
    g["ward_key"] = g.apply(lambda r: f"w{r.ward_no:03d}-{_slug(r.ward_name)}", axis=1)
    g["osm_id"] = g["@id"] if "@id" in g.columns else g["id"]
    g = g.to_crs(C.CRS_WGS84)
    zones = load_zones()
    reps = g.copy()
    reps["geometry"] = g.geometry.representative_point()
    joined = gpd.sjoin(reps[["ward_key", "geometry"]], zones[["zone", "geometry"]], how="left", predicate="within")
    joined = joined.drop_duplicates("ward_key")
    g = g.merge(joined[["ward_key", "zone"]], on="ward_key", how="left")
    g["zone"] = g["zone"].fillna("Unassigned")
    return g[["ward_key", "ward_no", "ward_name", "ward_name_full", "zone", "osm_id", "geometry"]].sort_values("ward_no").reset_index(drop=True)


def load_zones() -> gpd.GeoDataFrame:
    download_if_missing()
    z = gpd.read_file(C.ZONES_GEOJSON).to_crs(C.CRS_WGS84)
    z["zone"] = z["name"].str.replace("Greater Hyderabad Municipal Corporation ", "", regex=False).str.strip()
    return z[["zone", "geometry"]]


def city_bbox(buffer_deg: float = 0.02) -> tuple[float, float, float, float]:
    """(south, west, north, east) of the GHMC wards, slightly buffered."""
    w = load_wards()
    minx, miny, maxx, maxy = w.total_bounds
    return (miny - buffer_deg, minx - buffer_deg, maxy + buffer_deg, maxx + buffer_deg)
