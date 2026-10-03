"""Daily (1991→present) and hourly (2001→present) rainfall.

Primary: ERA5 reanalysis via the Open-Meteo archive API (~25 km grid).
Fallback (automatic if Open-Meteo rate-limits your IP): NASA POWER (MERRA-2 / IMERG-corrected, ~50 km).
The source used is recorded in datasets/raw/rainfall/source.json and shown in the app.
"""
from __future__ import annotations

import json
from datetime import date

import geopandas as gpd
import pandas as pd

from ml import config as C
from ml.pipeline.boundaries import load_wards, load_zones
from ml.pipeline.http import get_json

DAILY = C.RAIN_DIR / "era5_daily_by_zone.csv"
HOURLY = C.RAIN_DIR / "era5_hourly_city.csv"
SOURCE_FILE = C.RAIN_DIR / "source.json"
OM_CACHE = C.RAIN_DIR / "_cache"
NASA_CACHE = C.RAIN_DIR / "_cache_nasa"


def _points() -> dict[str, tuple[float, float]]:
    pts = {}
    zones = load_zones()
    for z, geom in zip(zones["zone"], zones.geometry):
        rp = geom.representative_point()
        pts[z] = (round(rp.y, 4), round(rp.x, 4))
    c = load_wards().to_crs(C.CRS_METRIC).union_all().centroid
    cc = gpd.GeoSeries([c], crs=C.CRS_METRIC).to_crs(C.CRS_WGS84).iloc[0]
    pts["City"] = (round(cc.y, 4), round(cc.x, 4))
    return pts


def _cells(pts: dict, step: float) -> dict[tuple[float, float], list[str]]:
    """Group points that fall in the same reanalysis grid cell, so each cell is downloaded once."""
    cells: dict[tuple[float, float], list[str]] = {}
    for name, (lat, lon) in pts.items():
        key = (round(round(lat / step) * step, 4), round(round(lon / step) * step, 4))
        cells.setdefault(key, []).append(name)
    return cells


def _years(start: date, end: date):
    for y in range(start.year, end.year + 1):
        yield max(start, date(y, 1, 1)), min(end, date(y, 12, 31))


# ---------- Open-Meteo (ERA5) ----------
def _om_daily(lat: float, lon: float) -> pd.DataFrame:
    frames = []
    for s, e in _years(C.RAIN_START, C.RAIN_END):
        d = get_json(C.OPEN_METEO_ARCHIVE, params={
            "latitude": lat, "longitude": lon, "start_date": str(s), "end_date": str(e),
            "daily": "precipitation_sum", "timezone": "Asia/Kolkata", "models": "era5"},
            cache_dir=OM_CACHE, pause=2.0)
        frames.append(pd.DataFrame({"date": d["daily"]["time"], "precip_mm": d["daily"]["precipitation_sum"]}))
    return pd.concat(frames, ignore_index=True)


def _om_hourly(lat: float, lon: float) -> pd.DataFrame:
    frames = []
    for s, e in _years(C.RAIN_HOURLY_START, C.RAIN_END):
        d = get_json(C.OPEN_METEO_ARCHIVE, params={
            "latitude": lat, "longitude": lon, "start_date": str(s), "end_date": str(e),
            "hourly": "precipitation", "timezone": "Asia/Kolkata", "models": "era5"},
            cache_dir=OM_CACHE, pause=2.0)
        frames.append(pd.DataFrame({"time": d["hourly"]["time"], "precip_mm": d["hourly"]["precipitation"]}))
        print(f"    hourly {s.year} done")
    return pd.concat(frames, ignore_index=True)


# ---------- NASA POWER ----------
def _nasa(url: str, lat: float, lon: float, s: date, e: date) -> dict:
    d = get_json(url, params={
        "parameters": "PRECTOTCORR", "community": "AG", "latitude": lat, "longitude": lon,
        "start": s.strftime("%Y%m%d"), "end": e.strftime("%Y%m%d"), "format": "JSON", "time-standard": "LST"},
        cache_dir=NASA_CACHE, pause=1.5, timeout=300)
    return d["properties"]["parameter"]["PRECTOTCORR"]


def _nasa_daily(lat: float, lon: float) -> pd.DataFrame:
    frames = []
    for s, e in _years(C.RAIN_START, C.RAIN_END):
        p = _nasa(C.NASA_POWER_DAILY, lat, lon, s, e)
        frames.append(pd.DataFrame({"date": pd.to_datetime(list(p.keys()), format="%Y%m%d").strftime("%Y-%m-%d"),
                                    "precip_mm": list(p.values())}))
    df = pd.concat(frames, ignore_index=True)
    df.loc[df["precip_mm"] < 0, "precip_mm"] = None   # -999 = missing
    return df


def _nasa_hourly(lat: float, lon: float) -> pd.DataFrame:
    frames = []
    for s, e in _years(C.RAIN_HOURLY_START, C.RAIN_END):
        p = _nasa(C.NASA_POWER_HOURLY, lat, lon, s, e)
        frames.append(pd.DataFrame({"time": pd.to_datetime(list(p.keys()), format="%Y%m%d%H").strftime("%Y-%m-%dT%H:%M"),
                                    "precip_mm": list(p.values())}))
        print(f"    hourly {s.year} done")
    df = pd.concat(frames, ignore_index=True)
    df.loc[df["precip_mm"] < 0, "precip_mm"] = None
    return df


SOURCES = {
    "era5": ("ERA5 reanalysis via Open-Meteo", 0.25, _om_daily, _om_hourly),
    "nasa": ("NASA POWER (MERRA-2, IMERG-corrected) daily/hourly", 0.5, _nasa_daily, _nasa_hourly),
}


def _fetch_daily(key: str, pts: dict) -> pd.DataFrame:
    label, step, daily_fn, _ = SOURCES[key]
    frames = []
    for (lat, lon), names in _cells(pts, step).items():
        print(f"  {label}: daily rainfall for {', '.join(names)} (cell {lat}, {lon}) ...")
        d = daily_fn(lat, lon)
        for n in names:
            frames.append(d.assign(zone=n, lat=lat, lon=lon))
    return pd.concat(frames, ignore_index=True)


def run(force: bool = False) -> None:
    C.ensure_dirs()
    pts = _points()
    src = json.loads(SOURCE_FILE.read_text()) if SOURCE_FILE.exists() else {}

    if not DAILY.exists() or force:
        try:
            df, used = _fetch_daily("era5", pts), "era5"
        except Exception as e:  # noqa: BLE001
            print(f"  Open-Meteo unavailable ({e}).\n  Switching to NASA POWER for daily rainfall ...")
            df, used = _fetch_daily("nasa", pts), "nasa"
        df.to_csv(DAILY, index=False)
        src["daily"] = SOURCES[used][0]
        SOURCE_FILE.write_text(json.dumps(src, indent=2))
        print(f"  saved {C.rel(DAILY)} ({len(df)} rows, {src['daily']})")
    else:
        print(f"  cached: {C.rel(DAILY)}")

    if not HOURLY.exists() or force:
        lat, lon = pts["City"]
        order = ["era5", "nasa"] if src.get("daily", "").startswith("ERA5") else ["nasa", "era5"]
        df = None
        for key in order:
            try:
                print(f"  {SOURCES[key][0]}: hourly rainfall for city centre (peak intensities) ...")
                df = SOURCES[key][3](lat, lon)
                src["hourly"] = SOURCES[key][0]
                break
            except Exception as e:  # noqa: BLE001
                print(f"  {SOURCES[key][0]} hourly unavailable ({e})")
        if df is None:
            print("  WARNING: no hourly rainfall source reachable; 1-hour return levels will be skipped.")
        else:
            df.to_csv(HOURLY, index=False)
            SOURCE_FILE.write_text(json.dumps(src, indent=2))
            print(f"  saved {C.rel(HOURLY)} ({len(df)} rows, {src['hourly']})")
    else:
        print(f"  cached: {C.rel(HOURLY)}")


if __name__ == "__main__":
    run()
