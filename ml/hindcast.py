"""October 2020 hindcast: does the digital twin point at the wards that actually flooded?

1. Real station rainfall for 13 Oct 2020 (TSDPS automatic weather stations, as published) is
   interpolated to every ward (inverse-distance weighting).
2. The simulator runs with conditions that held on the day: lakes full after a wet September and
   Himayat Sagar gates opened on 14 Oct.
3. The resulting ward ranking is compared with the wards named in October 2020 flood reports.

Several rankings are compared so the panel can see what each part contributes. The physics-only
ranking uses no labels at all, so it is a fully independent test. The ML-based rankings use
out-of-fold susceptibility, but their training labels include other October 2020 wards — say so.
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ml import config as C
from ml import risk
from ml.hazard import Scenario, combine_mechanisms, hazard
from ml.pipeline.boundaries import load_wards
from ml.pipeline.labels import load_reports

STATIONS_CSV = C.EXTERNAL / "oct2020_station_rainfall.csv"
OUT_JSON = C.ARTIFACTS / "hindcast_oct2020.json"
TSDPS_WINDOW_PREFIX = "13 Oct 2020, until 11 pm"
IDW_POWER = 2.0


def station_points() -> gpd.GeoDataFrame:
    s = pd.read_csv(STATIONS_CSV)
    s = s[s["window"].str.startswith(TSDPS_WINDOW_PREFIX) & s["ward_name_full"].notna()].copy()
    wards = load_wards()
    reps = wards.set_index("ward_name_full").geometry.representative_point()
    s["geometry"] = s["ward_name_full"].map(reps)
    s = s.dropna(subset=["geometry"])
    return gpd.GeoDataFrame(s, geometry="geometry", crs=C.CRS_WGS84).to_crs(C.CRS_METRIC)


def idw_to_wards(st: gpd.GeoDataFrame) -> pd.Series:
    wards = load_wards()
    pts = wards.to_crs(C.CRS_METRIC).geometry.representative_point()
    sx, sy, sv = st.geometry.x.to_numpy(), st.geometry.y.to_numpy(), st["rain_mm"].to_numpy(dtype=float)
    out = []
    for p in pts:
        d = np.hypot(sx - p.x, sy - p.y)
        if d.min() < 1.0:
            out.append(float(sv[d.argmin()]))
            continue
        w = 1.0 / d ** IDW_POWER
        out.append(float((w * sv).sum() / w.sum()))
    return pd.Series(out, index=wards["ward_key"].values, name="rain_mm")


def loo_station_check(st: gpd.GeoDataFrame) -> dict:
    """Leave-one-station-out: how well does IDW predict a station it did not see?"""
    errs = []
    for i in range(len(st)):
        rest = st.drop(st.index[i])
        p = st.geometry.iloc[i]
        d = np.hypot(rest.geometry.x - p.x, rest.geometry.y - p.y).to_numpy()
        w = 1.0 / np.maximum(d, 1.0) ** IDW_POWER
        pred = float((w * rest["rain_mm"].to_numpy()).sum() / w.sum())
        errs.append(pred - float(st["rain_mm"].iloc[i]))
    e = np.array(errs)
    return {"stations": int(len(st)), "mae_mm": round(float(np.abs(e).mean()), 1),
            "bias_mm": round(float(e.mean()), 1)}


def truth_labels(ward_keys: pd.Series, ward_names: pd.Series) -> np.ndarray:
    rep = load_reports()
    flooded = set(rep.loc[rep["event"].str.startswith("Oct 2020"), "ward_name_full"])
    return ward_names.isin(flooded).astype(int).to_numpy()


def _score(name: str, values: np.ndarray, y: np.ndarray, note: str) -> dict:
    k = int(y.sum())
    top = np.argsort(-values)[:k]
    return {"method": name, "roc_auc": round(float(roc_auc_score(y, values)), 3),
            "pr_auc": round(float(average_precision_score(y, values)), 3),
            "hits_in_top_k": int(y[top].sum()), "k": k, "note": note}


def run() -> dict | None:
    if not STATIONS_CSV.exists():
        print(f"  skipped: {C.rel(STATIONS_CSV)} not found")
        return None
    feats = pd.read_csv(C.WARD_FEATURES_CSV)
    preds = pd.read_csv(C.PREDICTIONS_CSV).drop(columns=["ward_name", "zone"])
    metrics = json.loads(C.METRICS_JSON.read_text(encoding="utf-8"))
    rstats = json.loads(C.RAINFALL_STATS_JSON.read_text(encoding="utf-8")) if C.RAINFALL_STATS_JSON.exists() else {}
    df = feats.merge(preds, on="ward_key", how="left")

    st = station_points()
    rain = idw_to_wards(st).reindex(df["ward_key"]).to_numpy()
    y = truth_labels(df["ward_key"], df["ward_name_full"])
    n_pos = int(y.sum())
    print(f"  {len(st)} stations interpolated to {len(df)} wards; {n_pos} wards reported flooded in Oct 2020")

    frac = risk.peak_fraction(rstats)
    day = Scenario(rain_24h_mm=float(np.mean(rain)), wet_antecedent=True, reservoir_release=True, peak_fraction=frac)
    hz = hazard(df, day, rain_mm=rain)
    hz_uniform = hazard(df, day)
    sus, src = risk.gated_susceptibility(df, metrics)
    full, dominant, _ = combine_mechanisms(sus, hz)
    full_uniform, _, _ = combine_mechanisms(sus, hz_uniform)

    results = [
        _score("Digital twin (station rain + gated ML + physics)", full, y,
               "The full system as the dashboard runs it."),
        _score("Physics only (station rain, no ML)", hz["hazard"].to_numpy(), y,
               "Uses no flood labels at all: a fully independent test."),
        _score("Digital twin with uniform rain", full_uniform, y,
               "Same model, but every ward gets the city-average rain. Shows what the station data adds."),
        _score("Rainfall amount only", rain, y, "Naive baseline: rank wards by how much rain fell."),
    ]
    if "susceptibility_any" in df:
        results.append(_score("ML susceptibility only (pooled)", df["susceptibility_any"].to_numpy(), y,
                              "Out-of-fold, but trained on labels that include other Oct 2020 wards."))
    base_hits = round(n_pos * n_pos / len(df), 1)

    out_rows = pd.DataFrame({
        "ward_key": df["ward_key"], "ward_name": df["ward_name"], "zone": df["zone"],
        "rain_mm": np.round(rain, 1), "risk": np.round(full, 4), "hazard": hz["hazard"].values,
        "dominant": dominant, "reported_flooded": y,
    }).sort_values("risk", ascending=False)
    out = {
        "event": "13–14 October 2020",
        "conditions": {"wet_antecedent": True, "reservoir_release": True, "peak_hour_fraction": round(frac, 3),
                       "drain_capacity_mm_hr": float(hz["effective_drain_capacity_mm_hr"].iloc[0])},
        "rainfall": {"source": "TSDPS automatic weather stations (13 Oct 2020, until 11 pm), via Telangana Today",
                     "stations_used": st[["station", "rain_mm", "ward_name_full"]].to_dict(orient="records"),
                     "interpolation": f"inverse-distance weighting, power {IDW_POWER}",
                     "leave_one_station_out": loo_station_check(st),
                     "ward_min_mm": round(float(np.min(rain)), 1), "ward_max_mm": round(float(np.max(rain)), 1)},
        "truth": {"definition": "wards named in any October 2020 flood report in datasets/labels/flood_reports.csv",
                  "n_wards": int(len(df)), "n_flooded": n_pos,
                  "random_expected_hits_in_top_k": base_hits},
        "results": results,
        "susceptibility_source": src,
        "wards": out_rows.to_dict(orient="records"),
        "caveats": [
            "Station locations are approximated by the representative point of the ward they are named after; "
            "stations not named after a ward (e.g. Hayathnagar, Charminar, Secunderabad) are left out.",
            "The TSDPS figures cover rain until 11 pm on 13 Oct; overnight totals were higher in places.",
            "Reported-flooded wards come from news and agency reports, so some flooded wards are missing.",
        ],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for r in results:
        print(f"    {r['method']:52s} ROC-AUC {r['roc_auc']:.3f} | hits in top {r['k']}: {r['hits_in_top_k']}")
    print(f"    (random ranking would get about {base_hits} hits)")
    print(f"  saved {C.rel(OUT_JSON)}")
    return out


if __name__ == "__main__":
    run()
