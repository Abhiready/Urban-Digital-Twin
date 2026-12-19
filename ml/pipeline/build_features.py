"""Assemble the ward-level feature table from cached raw layers.

Outputs:
  datasets/processed/ward_features.csv   — one row per ward, model features + labels
  datasets/processed/wards.geojson       — simplified ward geometry for the map
  datasets/processed/rainfall_stats.json — climatology, return periods, observed-vs-ERA5 validation
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd

from ml import config as C
from ml.pipeline import fetch_osm, fetch_rainfall
from ml.pipeline.boundaries import load_wards
from ml.pipeline.fetch_elevation import LAKES_OUT
from ml.pipeline.fetch_elevation import OUT as ELEV_CSV
from ml.pipeline.street_features import street_features
from ml.pipeline.labels import ward_labels
from ml.pipeline.observed_rainfall import load_imd_hyderabad, load_telangana_recent

RETURN_PERIODS = [2, 5, 10, 25, 50, 100]


# ---------- terrain -----------------------------------------------------------
def terrain_features(wards: gpd.GeoDataFrame) -> pd.DataFrame:
    e = pd.read_csv(ELEV_CSV).dropna(subset=["elevation_m"])
    city_median = e["elevation_m"].median()
    city_p25 = e["elevation_m"].quantile(0.25)
    g = e.groupby("ward_key")["elevation_m"]
    out = pd.DataFrame({
        "elev_mean_m": g.mean(),
        "elev_min_m": g.min(),
        "elev_std_m": g.std().fillna(0),
        "low_lying_frac": e.assign(low=e["elevation_m"] <= city_p25).groupby("ward_key")["low"].mean(),
    })
    out["rel_elev_m"] = out["elev_mean_m"] - city_median
    return out.reset_index()


# ---------- lakes upslope ----------------------------------------------------
def upstream_lake_feature(wards: gpd.GeoDataFrame, terr: pd.DataFrame) -> pd.DataFrame:
    """Area of lakes within R km of the ward whose water surface sits above the ward's mean ground level.

    These are the tanks that can breach or overflow *into* the ward (e.g. Gurram Cheruvu 2020,
    Vennalagadda 2016). Lakes below the ward cannot flood it, however close they are.
    """
    lakes = pd.read_csv(LAKES_OUT)
    lg = gpd.GeoDataFrame(lakes, geometry=gpd.points_from_xy(lakes.lon, lakes.lat), crs=C.CRS_WGS84).to_crs(C.CRS_METRIC)
    wm = wards.to_crs(C.CRS_METRIC).merge(terr[["ward_key", "elev_mean_m"]], on="ward_key")
    rows = []
    for key, geom, elev in zip(wm["ward_key"], wm.geometry, wm["elev_mean_m"]):
        near = lg[lg.geometry.distance(geom) <= C.UPSTREAM_LAKE_RADIUS_KM * 1000]
        up = near[near["elevation_m"] > elev]
        rows.append({"ward_key": key, "upstream_lake_ha_3km": float(up["area_ha"].sum()),
                     "upstream_lake_count_3km": int(len(up))})
    return pd.DataFrame(rows)


# ---------- hydrology & land cover (OSM) -------------------------------------
def osm_features(wards: gpd.GeoDataFrame) -> pd.DataFrame:
    wm = wards.to_crs(C.CRS_METRIC)
    area_km2 = wm.geometry.area / 1e6
    cent = wm.geometry.representative_point()

    water = gpd.read_file(fetch_osm.WATER).to_crs(C.CRS_METRIC)
    water = water[water.geometry.area > 2000]  # drop swimming pools / tiny tanks (< 0.2 ha)
    waterways = gpd.read_file(fetch_osm.WATERWAYS).to_crs(C.CRS_METRIC)
    green = gpd.read_file(fetch_osm.GREEN).to_crs(C.CRS_METRIC)
    builtup = gpd.read_file(fetch_osm.BUILTUP).to_crs(C.CRS_METRIC)
    roads = gpd.read_file(fetch_osm.ROADS).to_crs(C.CRS_METRIC)

    musi = waterways[waterways["name"].fillna("").str.contains("musi|మూసీ|moosi", case=False, regex=True)]
    if musi.empty:
        print("  WARNING: no waterway named Musi found in OSM layer; dist_musi_km set to NaN")
    musi_u = musi.union_all() if not musi.empty else None
    water_u = water.union_all() if not water.empty else None
    ww_u = waterways.union_all() if not waterways.empty else None
    green_u = green.union_all() if not green.empty else None
    built_u = builtup.union_all() if not builtup.empty else None
    roads_u = roads.union_all() if not roads.empty else None

    rows = []
    for key, geom, c, a in zip(wm["ward_key"], wm.geometry, cent, area_km2):
        buf = geom.buffer(C.WATERBODY_BUFFER_KM * 1000)
        rows.append({
            "ward_key": key,
            "area_km2": a,
            "dist_musi_km": c.distance(musi_u) / 1000 if musi_u is not None else np.nan,
            "dist_waterbody_km": c.distance(water_u) / 1000 if water_u is not None else np.nan,
            "waterbody_frac_500m": (buf.intersection(water_u).area / buf.area) if water_u is not None else 0.0,
            "drain_density_km_km2": (geom.intersection(ww_u).length / 1000 / a) if ww_u is not None else 0.0,
            "green_frac": (geom.intersection(green_u).area / geom.area) if green_u is not None else 0.0,
            "built_up_frac": (geom.intersection(built_u).area / geom.area) if built_u is not None else 0.0,
            "road_density_km_km2": (geom.intersection(roads_u).length / 1000 / a) if roads_u is not None else 0.0,
        })
    return pd.DataFrame(rows)


def imperviousness_index(df: pd.DataFrame) -> pd.Series:
    """0–1 proxy for sealed surface share from OSM built-up land use, major roads and green cover.

    OSM mapping completeness varies by area, so inputs are rank-normalised (robust to under-mapping).
    """
    b = df["built_up_frac"].rank(pct=True)
    r = df["road_density_km_km2"].rank(pct=True)
    built = 0.7 * b + 0.3 * r
    return (0.15 + 0.80 * built * (1 - df["green_frac"].clip(0, 1))).clip(0, 0.95)


# ---------- rainfall ---------------------------------------------------------
def gumbel_return_levels(annual_max: pd.Series) -> dict[str, float]:
    """Method-of-moments Gumbel (EV1) fit — the standard approach in Indian hydrology practice."""
    x = annual_max.dropna().values
    mu_hat, s = x.mean(), x.std(ddof=1)
    alpha = s * np.sqrt(6) / np.pi
    u = mu_hat - 0.5772 * alpha
    return {str(T): float(u - alpha * np.log(-np.log(1 - 1 / T))) for T in RETURN_PERIODS}


def rainfall_features_and_stats(wards: gpd.GeoDataFrame) -> tuple[pd.DataFrame, dict]:
    daily = pd.read_csv(fetch_rainfall.DAILY, parse_dates=["date"])
    daily["year"] = daily["date"].dt.year
    last_full_year = daily["date"].max().year - (0 if daily["date"].max().month == 12 and daily["date"].max().day == 31 else 1)
    full = daily[daily["year"] <= last_full_year]

    per_zone = full.groupby("zone").agg(
        rain_mean_annual_mm=("precip_mm", lambda s: s.sum() / full["year"].nunique()),
        rain_p99_daily_mm=("precip_mm", lambda s: s[s > 0].quantile(0.99)),
    ).reset_index()
    zmap = per_zone.set_index("zone")
    city = zmap.loc["City"] if "City" in zmap.index else zmap.mean()
    feat = wards[["ward_key", "zone"]].copy()
    for col in ("rain_mean_annual_mm", "rain_p99_daily_mm"):
        feat[col] = feat["zone"].map(zmap[col]).fillna(city[col])

    city_daily = full[full["zone"] == "City"].copy()
    ann = city_daily.groupby("year")["precip_mm"].agg(total="sum", max_1day="max")
    src = json.loads(fetch_rainfall.SOURCE_FILE.read_text()) if fetch_rainfall.SOURCE_FILE.exists() else {}
    stats: dict = {
        "source": src.get("daily", "ERA5 reanalysis via Open-Meteo archive API"),
        "source_hourly": src.get("hourly"),
        "period": [int(ann.index.min()), int(ann.index.max())],
        "annual": [{"year": int(y), "total_mm": round(float(r.total), 1), "max_1day_mm": round(float(r.max_1day), 1)}
                   for y, r in ann.iterrows()],
        "monthly_climatology_mm": {int(m): round(float(v), 1) for m, v in
                                   city_daily.groupby(city_daily["date"].dt.month)["precip_mm"].sum().div(ann.shape[0]).items()},
        "return_levels_1day_mm": gumbel_return_levels(ann["max_1day"]),
        "top_days": [{"date": d.strftime("%Y-%m-%d"), "mm": round(float(v), 1)} for d, v in
                     city_daily.nlargest(10, "precip_mm").set_index("date")["precip_mm"].items()],
        "zones": per_zone.round(1).to_dict(orient="records"),
    }
    if fetch_rainfall.HOURLY.exists():
        h = pd.read_csv(fetch_rainfall.HOURLY, parse_dates=["time"])
        h["year"] = h["time"].dt.year
        h = h[h["year"] <= last_full_year]
        hmax = h.groupby("year")["precip_mm"].max()
        stats["return_levels_1hour_mm"] = gumbel_return_levels(hmax)
        h["date"] = h["time"].dt.date
        dd = h.groupby("date")["precip_mm"].agg(["sum", "max"])
        heavy = dd[dd["sum"] >= 50]
        stats["peak_hour_fraction_heavy_days"] = round(float((heavy["max"] / heavy["sum"]).median()), 3) if len(heavy) else None

    imd = load_imd_hyderabad()
    if imd is not None:
        stats["imd_observed"] = {
            "source": "IMD Hyderabad rainfall via OpenCity",
            "annual": [{"year": int(r.year), "total_mm": round(float(r.annual_mm), 1)} for r in imd.itertuples()],
        }
        merged = ann.reset_index().merge(imd[["year", "annual_mm"]], on="year")
        if len(merged) >= 5:
            stats["validation_era5_vs_imd"] = {
                "years": int(len(merged)),
                "pearson_r": round(float(merged["total"].corr(merged["annual_mm"])), 3),
                "mean_bias_mm": round(float((merged["total"] - merged["annual_mm"]).mean()), 1),
                "note": "Gridded reanalysis (25–50 km) smooths convective extremes, so a negative bias on peaks is expected.",
            }
    tg = load_telangana_recent()
    if tg is not None and not tg.empty:
        top = tg.sort_values("rain_mm", ascending=False).head(15)
        stats["telangana_recent"] = {
            "source": "Telangana Open Data Portal",
            "rows": int(len(tg)),
            "max_daily_mm": round(float(tg["rain_mm"].max()), 1),
            "top_observations": [{"date": (d.strftime("%Y-%m-%d") if pd.notna(d) else None), "mandal": m, "mm": round(float(v), 1)}
                                 for d, m, v in zip(top["date"], top["mandal"], top["rain_mm"])],
        }
    return feat.drop(columns=["zone"]), stats


# ---------- main -------------------------------------------------------------
def run() -> pd.DataFrame:
    C.ensure_dirs()
    wards = load_wards()
    print("  terrain features ...")
    terr = terrain_features(wards)
    print("  OSM hydrology & land-cover features ...")
    osm = osm_features(wards)
    print("  rainfall features & statistics ...")
    rain, stats = rainfall_features_and_stats(wards)
    print("  lakes upslope of each ward ...")
    ups = upstream_lake_feature(wards, terr)
    print("  street-level proxies (culverts, nala & lake encroachment, depressions, slope) ...")
    street = street_features(wards)
    labels = ward_labels(wards)

    df = wards.drop(columns="geometry").merge(terr, on="ward_key", how="left") \
        .merge(osm, on="ward_key", how="left").merge(rain, on="ward_key", how="left") \
        .merge(ups, on="ward_key", how="left").merge(street, on="ward_key", how="left").merge(labels, on="ward_key", how="left")
    df["imperviousness"] = imperviousness_index(df)
    df["dist_musi_km"] = df["dist_musi_km"].fillna(df["dist_musi_km"].max())
    df = df.round(4)
    df.to_csv(C.WARD_FEATURES_CSV, index=False)
    print(f"  saved {C.rel(C.WARD_FEATURES_CSV)}  ({len(df)} wards, {int(df.flood_reported.sum())} with flood reports)")

    g = wards[["ward_key", "geometry"]].copy()
    g["geometry"] = g.geometry.simplify(0.00015, preserve_topology=True)
    g.to_file(C.WARDS_OUT_GEOJSON, driver="GeoJSON")
    C.RAINFALL_STATS_JSON.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"  saved {C.rel(C.WARDS_OUT_GEOJSON)} and {C.rel(C.RAINFALL_STATS_JSON)}")
    return df


if __name__ == "__main__":
    run()