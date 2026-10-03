"""Sample terrain elevation inside every ward from the Copernicus GLO-90 DEM (via Open-Meteo)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from shapely.geometry import Point

from ml import config as C
from ml.pipeline.boundaries import load_wards
from ml.pipeline.http import get_json

OUT = C.ELEV_DIR / "ward_elevation_samples.csv"


def _sample_points(poly_metric, spacing: float, max_pts: int) -> list[Point]:
    minx, miny, maxx, maxy = poly_metric.bounds
    xs = np.arange(minx + spacing / 2, maxx, spacing)
    ys = np.arange(miny + spacing / 2, maxy, spacing)
    pts = [Point(x, y) for x in xs for y in ys if poly_metric.contains(Point(x, y))]
    if len(pts) > max_pts:
        idx = np.linspace(0, len(pts) - 1, max_pts).astype(int)
        pts = [pts[i] for i in idx]
    pts.append(poly_metric.representative_point())
    return pts


def build_sample_table() -> pd.DataFrame:
    wards = load_wards()
    wm = wards.to_crs(C.CRS_METRIC)
    rows = []
    for key, geom in zip(wm["ward_key"], wm.geometry):
        for p in _sample_points(geom, C.ELEV_GRID_SPACING_M, C.ELEV_MAX_POINTS_PER_WARD):
            rows.append({"ward_key": key, "x": p.x, "y": p.y})
    df = pd.DataFrame(rows)
    import geopandas as gpd
    pts = gpd.GeoSeries(gpd.points_from_xy(df.x, df.y), crs=C.CRS_METRIC).to_crs(C.CRS_WGS84)
    df["lat"] = pts.y.round(6)
    df["lon"] = pts.x.round(6)
    return df[["ward_key", "lat", "lon"]]


SOURCE_FILE = C.ELEV_DIR / "source.txt"
LAKES_OUT = C.ELEV_DIR / "lake_elevations.csv"


def _openmeteo(df: pd.DataFrame) -> list[float]:
    out, cache = [], C.ELEV_DIR / "_cache"
    for i in range(0, len(df), 100):
        chunk = df.iloc[i:i + 100]
        data = get_json(C.OPEN_METEO_ELEVATION, params={
            "latitude": ",".join(map(str, chunk.lat)),
            "longitude": ",".join(map(str, chunk.lon)),
        }, cache_dir=cache, pause=1.5)
        out.extend(data["elevation"])
        print(f"    {min(i + 100, len(df))}/{len(df)} points")
    return out


def _opentopodata(df: pd.DataFrame) -> list[float]:
    """Fallback: OpenTopoData public API (SRTM 90 m). Limits: 100 points/request, 1 request/s, 1000/day."""
    out, cache = [], C.ELEV_DIR / "_cache_srtm"
    for i in range(0, len(df), 100):
        chunk = df.iloc[i:i + 100]
        data = get_json(C.OPENTOPODATA_SRTM, params={
            "locations": "|".join(f"{a},{b}" for a, b in zip(chunk.lat, chunk.lon)),
            "interpolation": "bilinear",
        }, cache_dir=cache, pause=1.2)
        if data.get("status") != "OK":
            raise RuntimeError(f"OpenTopoData error: {data.get('error') or data}")
        out.extend(r["elevation"] for r in data["results"])
        print(f"    {min(i + 100, len(df))}/{len(df)} points")
    return out


def run(force: bool = False) -> pd.DataFrame:
    C.ensure_dirs()
    if OUT.exists() and not force:
        print(f"  elevation samples cached: {C.rel(OUT)}")
        return pd.read_csv(OUT)
    df = build_sample_table()
    print(f"  requesting elevation for {len(df)} points across {df.ward_key.nunique()} wards ...")
    try:
        elev = _openmeteo(df)
        source = "Copernicus GLO-90 DEM via Open-Meteo"
    except Exception as e:  # noqa: BLE001  (rate limit or outage -> use the fallback for ALL points, for consistency)
        print(f"  Open-Meteo unavailable ({e}).\n  Switching to OpenTopoData (SRTM 90 m) for all points ...")
        elev = _opentopodata(df)
        source = "SRTM 90 m via OpenTopoData"
    df["elevation_m"] = elev
    if df["elevation_m"].isna().any():
        print(f"  note: {int(df.elevation_m.isna().sum())} points had no elevation and were dropped")
        df = df.dropna(subset=["elevation_m"])
    df.to_csv(OUT, index=False)
    SOURCE_FILE.write_text(source, encoding="utf-8")
    print(f"  saved {C.rel(OUT)}  (source: {source})")
    return df


def run_lakes(force: bool = False) -> pd.DataFrame:
    """Water-surface elevation of every mapped lake (for the 'lakes upslope of this ward' feature)."""
    import geopandas as gpd
    from ml.pipeline import fetch_osm
    if LAKES_OUT.exists() and not force:
        print(f"  cached: {C.rel(LAKES_OUT)}")
        return pd.read_csv(LAKES_OUT)
    water = gpd.read_file(fetch_osm.WATER)
    wm = water.to_crs(C.CRS_METRIC)
    keep = wm.geometry.area > 2000
    water, wm = water[keep].reset_index(drop=True), wm[keep].reset_index(drop=True)
    pts = wm.geometry.representative_point().to_crs(C.CRS_WGS84)
    df = pd.DataFrame({"lake_id": range(len(water)), "name": water["name"].fillna(""),
                       "area_ha": (wm.geometry.area / 1e4).round(3),
                       "lat": pts.y.round(6), "lon": pts.x.round(6)})
    print(f"  requesting water-surface elevation for {len(df)} lakes ...")
    used = (SOURCE_FILE.read_text().strip() if SOURCE_FILE.exists() else "")
    try:
        if "SRTM" in used:
            raise RuntimeError("use the same DEM as the ward samples")
        df["elevation_m"] = _openmeteo(df)
    except Exception as e:  # noqa: BLE001
        print(f"  using OpenTopoData SRTM for lakes ({e})")
        df["elevation_m"] = _opentopodata(df)
    df = df.dropna(subset=["elevation_m"])
    df.to_csv(LAKES_OUT, index=False)
    print(f"  saved {C.rel(LAKES_OUT)}")
    return df


if __name__ == "__main__":
    run()
    run_lakes()
