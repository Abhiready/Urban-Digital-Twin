"""Business logic: scenario simulation and explanations."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from ml import config as C
from ml import risk
from ml.hazard import MECHANISMS, Scenario, combine_mechanisms, hazard, urbanized_features

from .store import store

_explainers: dict = {}


def _explainer(target: str):
    m = store.models[target]["model"]
    ex = _explainers.get(target)
    if ex is None or ex[0] is not m:
        _explainers[target] = (m, shap.TreeExplainer(m))
    return _explainers[target][1]


def _model_proba(target: str, df: pd.DataFrame) -> np.ndarray:
    b = store.models[target]
    X = df[b["features"]].astype(float).fillna(pd.Series(b["fill"]))
    return b["model"].predict_proba(X)[:, 1]


def peak_fraction() -> float:
    return risk.peak_fraction(store.rainfall)


def mechanism_susceptibility(df: pd.DataFrame, urbanization_pct: float) -> tuple[dict, dict]:
    urb = urbanized_features(df, urbanization_pct) if urbanization_pct > 0 else None

    def delta(t: str) -> np.ndarray:
        return _model_proba(t, urb) - _model_proba(t, df)

    return risk.gated_susceptibility(df, store.metrics, delta if urb is not None and store.models else None, simulator=True)


def simulate(params: dict) -> dict:
    df = store.ward_table()
    params = dict(params)
    sc = Scenario(**params, peak_fraction=peak_fraction())
    feats = urbanized_features(df, sc.urbanization_pct) if sc.urbanization_pct > 0 else df
    sus, src = mechanism_susceptibility(df, sc.urbanization_pct)
    hz = hazard(feats, sc)
    risk_arr, dominant, per = combine_mechanisms(sus, hz)
    out = hz.copy()
    out["ward_name"] = df["ward_name"].values
    out["zone"] = df["zone"].values
    for m in MECHANISMS:
        out[f"susceptibility_{m}"] = [None if np.isnan(v) else round(float(v), 4) for v in sus[m]]
        out[f"risk_{m}"] = np.round(per[m], 4)
    out["risk"] = risk_arr.round(4)
    out["dominant"] = dominant
    out["band"] = [C.risk_band(r) for r in risk_arr]
    counts = out["band"].value_counts().reindex([b for _, b in C.RISK_BANDS], fill_value=0).to_dict()
    top = out.sort_values("risk", ascending=False).head(10)
    hi = out[out["risk"] >= 0.5]
    return {
        "params": {**params, "peak_intensity_mm_hr_used": round(sc.peak, 1),
                   "drain_capacity_mm_hr_used": float(hz["effective_drain_capacity_mm_hr"].iloc[0])},
        "summary": {
            "band_counts": {k: int(v) for k, v in counts.items()},
            "mean_risk": round(float(risk_arr.mean()), 4),
            "wards_high_or_above": int(len(hi)),
            "high_by_mechanism": {m: int((hi["dominant"] == m).sum()) for m in MECHANISMS},
            "mean_runoff_mm": round(float(hz["runoff_mm"].mean()), 1),
            "wards_drain_overloaded": int((hz["drain_overload"] > 0).sum()),
            "zone_mean_risk": out.groupby("zone")["risk"].mean().round(3).sort_values(ascending=False).to_dict(),
            "top_wards": top[["ward_key", "ward_name", "zone", "risk", "band", "dominant"]].to_dict(orient="records"),
            "susceptibility_source": src,
        },
        "wards": out.to_dict(orient="records"),
    }


def explain(ward_key: str, target: str | None = None, urbanization_pct: float = 0.0) -> dict:
    t = store.resolve(target)
    df = store.ward_table(t)
    row = df[df["ward_key"] == ward_key]
    if row.empty:
        raise KeyError(ward_key)
    feats = urbanized_features(row, urbanization_pct) if urbanization_pct > 0 else row
    b = store.models[t]
    X = feats[b["features"]].astype(float).fillna(pd.Series(b["fill"]))
    cached = store.shap.get(t, {}).get("values", {})
    if urbanization_pct <= 0 and ward_key in cached:
        vals, base = np.array(cached[ward_key]), store.shap[t]["base_value"]
    else:
        ex = _explainer(t)
        sv = ex.shap_values(X)
        sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
        vals = sv[0, :, 1] if sv.ndim == 3 else sv[0]
        base = float(np.atleast_1d(ex.expected_value)[-1])
    contribs = [{"feature": f, "label": C.FEATURE_LABELS.get(f, f), "value": round(float(X.iloc[0][f]), 4),
                 "shap": round(float(v), 5)} for f, v in zip(b["features"], vals)]
    contribs.sort(key=lambda d: abs(d["shap"]), reverse=True)
    return {"ward_key": ward_key, "target": t, "target_label": C.TARGETS[t], "model": b["name"],
            "base_value": round(float(base), 5),
            "output_scale": "probability" if b["name"] == "Random Forest" else "log-odds",
            "urbanization_pct": urbanization_pct, "contributions": contribs}


def presets() -> list[dict]:
    r = store.rainfall or {}
    rl = r.get("return_levels_1day_mm", {})
    frac = peak_fraction()
    items = [{"id": "typical", "label": "Typical heavy monsoon day", "rain_24h_mm": 65,
              "note": "IMD 'heavy rain' threshold is 64.5 mm/day"}]
    for T in ("2", "10", "25", "100"):
        if T in rl:
            items.append({"id": f"rp{T}", "label": f"{T}-year storm", "rain_24h_mm": round(rl[T]),
                          "note": f"Gumbel 1-day return level from {r.get('source', 'reanalysis')} annual maxima; gridded data underestimates local peaks"})
    items.append({"id": "oct2020", "label": "October 2020 replay", "rain_24h_mm": 200, "wet_antecedent": True,
                  "reservoir_release": True,
                  "note": "Many areas recorded over 200 mm in 24 h on 13–14 Oct 2020; lakes were full and Musi gates opened"})
    for it in items:
        it["peak_intensity_mm_hr"] = round(it["rain_24h_mm"] * frac, 1)
    return items
