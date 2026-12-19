"""Capstone-II street-level proxy features, built from the cached OpenStreetMap and DEM layers.

GHMC's storm-drain network and HYDRAA's geolocated waterlogging points are not public, so these
features approximate what they would tell us using data that is public (proposal, Objective 1):

  culvert_density_per_km2  Road–nala crossings per km². Each crossing is a culvert or small bridge:
                           the choke points that silt and garbage block first.
  dist_nala_km             Distance from the ward centre to the nearest nala/stream/drain (not the Musi).
  nala_encroach_frac       Share of a 30 m strip along each nala that is built-up land or major road:
                           a proxy for nalas narrowed by encroachment.
  lake_encroach_frac       Share of a 50 m ring around each lake that is built-up land or major road:
                           a proxy for full-tank-level encroachment and weakened bunds.
  lake_density_per_km2     Lakes (> 0.2 ha) touching the ward per km²: tank cascades that can overflow
                           into one another.
  sink_frac                Share of the ward's elevation samples that sit lower than every neighbour
                           within 500 m: natural depressions where water ponds.
  slope_mean_pct           Mean terrain slope (%) between neighbouring elevation samples. Flat wards
                           drain slowly.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.ops import unary_union

from ml import config as C
from ml.pipeline import fetch_osm
from ml.pipeline.fetch_elevation import OUT as ELEV_CSV

NALA_KINDS = {"stream", "drain", "canal", "ditch"}
NALA_BUFFER_M = 30
LAKE_RING_M = 50
ROAD_HALF_WIDTH_M = 8          # major roads drawn as lines; 8 m each side ≈ a 4-lane carriageway
NEIGHBOUR_RADIUS_M = 500       # elevation samples are on a 350 m grid, so this reaches the 8 neighbours


def _nalas() -> gpd.GeoDataFrame:
    ww = gpd.read_file(fetch_osm.WATERWAYS).to_crs(C.CRS_METRIC)
    is_musi = ww["name"].fillna("").str.contains("musi|మూసీ|moosi", case=False, regex=True)
    kind = ww["kind"].fillna("") if "kind" in ww else pd.Series("", index=ww.index)
    return ww[~is_musi & (kind.isin(NALA_KINDS) | (kind == ""))]


def network_features(wards: gpd.GeoDataFrame) -> pd.DataFrame:
    wm = wards.to_crs(C.CRS_METRIC)
    area_km2 = wm.geometry.area / 1e6
    cent = wm.geometry.representative_point()

    nalas = _nalas()
    roads = gpd.read_file(fetch_osm.ROADS).to_crs(C.CRS_METRIC)
    water = gpd.read_file(fetch_osm.WATER).to_crs(C.CRS_METRIC)
    water = water[water.geometry.area > 2000]
    built = gpd.read_file(fetch_osm.BUILTUP).to_crs(C.CRS_METRIC)

    nala_u = unary_union(list(nalas.geometry)) if len(nalas) else None
    road_u = unary_union(list(roads.geometry)) if len(roads) else None
    water_u = unary_union(list(water.geometry)) if len(water) else None
    # "sealed" = built-up land use plus the footprint of major roads
    sealed_parts = list(built.geometry)
    if road_u is not None:
        sealed_parts.append(road_u.buffer(ROAD_HALF_WIDTH_M))
    sealed_u = unary_union(sealed_parts) if sealed_parts else None

    crossings = nala_u.intersection(road_u) if (nala_u is not None and road_u is not None) else None
    cross_pts = []
    if crossings is not None and not crossings.is_empty:
        geoms = getattr(crossings, "geoms", [crossings])
        for g in geoms:
            if g.geom_type == "Point":
                cross_pts.append(g)
            elif not g.is_empty:                          # overlapping segments: count once
                cross_pts.append(g.representative_point())
    cross = gpd.GeoSeries(cross_pts, crs=C.CRS_METRIC)

    nala_strip = nala_u.buffer(NALA_BUFFER_M) if nala_u is not None else None
    lake_ring = water_u.buffer(LAKE_RING_M).difference(water_u) if water_u is not None else None

    rows = []
    for key, geom, c, a in zip(wm["ward_key"], wm.geometry, cent, area_km2):
        n_cross = int(cross.within(geom).sum()) if len(cross) else 0
        strip = nala_strip.intersection(geom) if nala_strip is not None else None
        ring = lake_ring.intersection(geom) if lake_ring is not None else None
        lakes_here = int(water.intersects(geom).sum()) if len(water) else 0
        rows.append({
            "ward_key": key,
            "culvert_density_per_km2": n_cross / a,
            "dist_nala_km": c.distance(nala_u) / 1000 if nala_u is not None else np.nan,
            "nala_encroach_frac": (strip.intersection(sealed_u).area / strip.area)
                                  if strip is not None and strip.area > 0 and sealed_u is not None else 0.0,
            "lake_encroach_frac": (ring.intersection(sealed_u).area / ring.area)
                                  if ring is not None and ring.area > 0 and sealed_u is not None else 0.0,
            "lake_density_per_km2": lakes_here / a,
        })
    return pd.DataFrame(rows)


def terrain_micro_features() -> pd.DataFrame:
    """Depressions and slope from the Copernicus DEM samples (city-wide neighbour search)."""
    e = pd.read_csv(ELEV_CSV).dropna(subset=["elevation_m"]).reset_index(drop=True)
    pts = gpd.GeoSeries(gpd.points_from_xy(e.lon, e.lat), crs=C.CRS_WGS84).to_crs(C.CRS_METRIC)
    xy = np.column_stack([pts.x.values, pts.y.values])
    z = e["elevation_m"].to_numpy(dtype=float)

    # brute-force neighbour search: ~3,400 points, fine in memory
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    nb = (d2 > 1.0) & (d2 <= NEIGHBOUR_RADIUS_M ** 2)
    sink = np.zeros(len(z), dtype=bool)
    slope = np.full(len(z), np.nan)
    for i in range(len(z)):
        j = np.where(nb[i])[0]
        if len(j) < 3:          # edge of the city: not enough neighbours to judge
            continue
        sink[i] = bool((z[j] > z[i]).all())
        slope[i] = float(np.mean(np.abs(z[j] - z[i]) / np.sqrt(d2[i, j]))) * 100
    e["sink"] = sink
    e["slope_pct"] = slope
    g = e.groupby("ward_key")
    return pd.DataFrame({
        "sink_frac": g["sink"].mean(),
        "slope_mean_pct": g["slope_pct"].mean(),
    }).reset_index()


def street_features(wards: gpd.GeoDataFrame) -> pd.DataFrame:
    out = network_features(wards).merge(terrain_micro_features(), on="ward_key", how="left")
    out["slope_mean_pct"] = out["slope_mean_pct"].fillna(out["slope_mean_pct"].median())
    out["sink_frac"] = out["sink_frac"].fillna(0.0)
    out["dist_nala_km"] = out["dist_nala_km"].fillna(out["dist_nala_km"].max())
    return out