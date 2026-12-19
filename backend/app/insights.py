"""Plain-English ward summaries and a confidence indicator (Capstone-II, Objective 3).

`summarize()` turns a SHAP explanation into two or three sentences a ward officer can read without
knowing what SHAP is. `confidence()` says how far the score can be trusted, based on the model's
measured skill (the same minimum-skill gate the simulator uses) and on whether this ward looks like
the wards the model learned from.
"""
from __future__ import annotations

from ml import config as C
from ml.risk import model_skill

# How each feature reads as a short noun phrase: (above city median, below city median).
# The ward's value picks the phrase; SHAP only decides whether it raises or lowers the score.
# {v} value, {p} value as a percentage.
PHRASES = {
    "elev_mean_m": ("higher ground ({v:.0f} m)", "lower ground ({v:.0f} m)"),
    "rel_elev_m": ("ground {a:.0f} m above the city median", "ground {a:.0f} m below the city median"),
    "elev_std_m": ("uneven terrain", "fairly even terrain"),
    "low_lying_frac": ("a large low-lying share ({p})", "little low-lying ground ({p})"),
    "dist_musi_km": ("lying {v:.1f} km from the Musi, farther than most wards", "lying {v:.1f} km from the Musi, nearer than most wards"),
    "dist_waterbody_km": ("the nearest lake {v:.2f} km away, farther than most", "a lake close by ({v:.2f} km)"),
    "waterbody_frac_500m": ("more lake water nearby than most wards ({p} within 500 m)", "less lake water nearby than most wards ({p} within 500 m)"),
    "drain_density_km_km2": ("a dense network of mapped nalas", "few mapped nalas"),
    "built_up_frac": ("a high built-up share ({p})", "a low built-up share ({p})"),
    "road_density_km_km2": ("a dense road network", "a sparse road network"),
    "green_frac": ("plenty of green cover ({p})", "little green cover ({p})"),
    "imperviousness": ("a heavily sealed surface ({p})", "a less sealed surface ({p})"),
    "upstream_lake_ha_3km": ("large lakes upslope ({v:.0f} ha within 3 km)", "few lakes upslope ({v:.0f} ha within 3 km)"),
    "rain_p99_daily_mm": ("heavier extreme rain in its zone", "lighter extreme rain in its zone"),
    "culvert_density_per_km2": ("many road–nala crossings (culverts)", "few road–nala crossings"),
    "dist_nala_km": ("the nearest nala {v:.1f} km away, farther than most", "a nala close by ({v:.2f} km)"),
    "nala_encroach_frac": ("buildings crowding its nalas ({p})", "open land along its nalas"),
    "lake_encroach_frac": ("buildings crowding its lake shores ({p})", "open lake shores"),
    "lake_density_per_km2": ("many lakes and tanks", "few lakes and tanks"),
    "sink_frac": ("many natural hollows ({p})", "few natural hollows ({p})"),
    "slope_mean_pct": ("steeper ground ({v:.1f}% slope)", "flat ground ({v:.1f}% slope)"),
}


def _phrase(feature: str, value: float | None, median: float | None) -> str:
    pair = PHRASES.get(feature)
    label = C.FEATURE_LABELS.get(feature, feature).lower()
    if pair is None or value is None:
        return label
    above = median is None or value > median   # equal to the city median (often 0) reads as "low"
    tmpl = pair[0] if above else pair[1]
    try:
        return tmpl.format(v=value, a=abs(value), p=f"{value:.0%}")
    except (ValueError, TypeError):
        return label


def _join(parts: list[str]) -> str:
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def summarize(explanation: dict, city_median: dict, score: float | None) -> dict:
    contribs = [c for c in explanation.get("contributions", []) if abs(c["shap"]) > 1e-6]
    ups = [c for c in contribs if c["shap"] > 0][:3]
    downs = [c for c in contribs if c["shap"] < 0][:2]
    lab = explanation.get("target_label", "flooding")
    mech = lab[:1].lower() + lab[1:]
    if score is None:
        level = "has no score"
    elif score >= 0.6:
        level = "scores high"
    elif score >= 0.35:
        level = "scores moderate"
    else:
        level = "scores low"
    ph = lambda c: _phrase(c["feature"], c["value"], city_median.get(c["feature"]))
    sentences = [f"This ward {level} for {mech}."]
    up_s = "Pushing it up: " + _join([ph(c) for c in ups]) + "." if ups else None
    down_s = "Holding it down: " + _join([ph(c) for c in downs]) + "." if downs else None
    # lead with whichever side moves the score more
    if sum(abs(c["shap"]) for c in downs) > sum(abs(c["shap"]) for c in ups):
        up_s, down_s = down_s, up_s
    sentences += [x for x in (up_s, down_s) if x]
    if not ups and not downs:
        sentences.append("No single factor moves it much.")
    return {"text": " ".join(sentences),
            "drivers_up": [c["feature"] for c in ups], "drivers_down": [c["feature"] for c in downs]}


def confidence(metrics: dict, target: str, ward_row: dict, feature_table) -> dict:
    """High / Moderate / Low, from measured skill plus whether the ward is typical of the training data."""
    skill = model_skill(metrics, target)
    t = (metrics.get("targets") or {}).get(target, {})
    deployed = t.get("deployed_model")
    spatial = (((t.get("models") or {}).get(deployed) or {}).get("spatial_cv_leave_one_zone_out") or {}).get("roc_auc")
    reasons = []
    if skill is None:
        return {"level": "Low", "skill": None, "spatial_skill": None,
                "reasons": ["No model has been trained for this flood type, so the twin uses physics only."]}
    if skill >= 0.80:
        level = "High"
        reasons.append(f"The model ranks flooded wards above dry ones {skill:.0%} of the time in cross-validation.")
    elif skill >= C.MIN_SKILL_ROC_AUC:
        level = "Moderate"
        reasons.append(f"Cross-validated ROC-AUC is {skill:.2f}: useful, but not sharp.")
    else:
        level = "Low"
        reasons.append(f"Cross-validated ROC-AUC is {skill:.2f}, below the {C.MIN_SKILL_ROC_AUC} bar, "
                       "so the simulator ignores this score and relies on the physics model.")
    if spatial is not None and spatial < skill - 0.1 and level == "High":
        level = "Moderate"
        reasons.append(f"It drops to {spatial:.2f} on a zone it never saw, so treat new areas with care.")
    # Out-of-range check: how many of the ward's features fall outside the 5th–95th percentile band
    feats = [f for f in C.FEATURES if f in feature_table]
    unusual = []
    for f in feats:
        v = ward_row.get(f)
        if v is None:
            continue
        lo, hi = feature_table[f].quantile([0.05, 0.95])
        if v < lo or v > hi:
            unusual.append(C.FEATURE_LABELS.get(f, f).lower())
    if len(unusual) >= 3:
        if level == "High":
            level = "Moderate"
        elif level == "Moderate":
            level = "Low"
        reasons.append("This ward is unusual for the city on " + _join(unusual[:3])
                       + ", so the model has seen few wards like it.")
    has_report = ward_row.get(f"label_{target}") == 1 or (target == "any" and ward_row.get("flood_reported") == 1)
    if has_report:
        reasons.append("A cited news report confirms flooding of this type here.")
    return {"level": level, "skill": round(skill, 3), "spatial_skill": spatial,
            "unusual_features": unusual, "reasons": reasons}


def progress() -> dict:
    """Capstone-I vs now: labels, features, model skill (with label/feature attribution) and the hindcast."""
    import json

    import pandas as pd

    def _load(p):
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    base_dir = C.ARTIFACTS / "baseline_capstone1"
    abl = _load(C.ARTIFACTS / "ablation.json")
    hc_old = _load(base_dir / "hindcast_oct2020.json")
    hc_new = _load(C.ARTIFACTS / "hindcast_oct2020.json")
    m_new = _load(C.METRICS_JSON) or {}
    reports = pd.read_csv(C.FLOOD_REPORTS_CSV) if C.FLOOD_REPORTS_CSV.exists() else None

    def _hc(h):
        if not h:
            return None
        r = {x["method"]: x for x in h.get("results", [])}
        twin = next((v for k, v in r.items() if k.startswith("Digital twin (station")), None)
        phys = next((v for k, v in r.items() if k.startswith("Physics only")), None)
        return {"twin_roc_auc": twin and twin["roc_auc"], "twin_hits": twin and twin["hits_in_top_k"],
                "physics_roc_auc": phys and phys["roc_auc"], "k": twin and twin["k"],
                "n_flooded": h.get("truth", {}).get("n_flooded")}

    labels_now = None
    if reports is not None:
        labels_now = {"reports": int(len(reports)), "wards": int(reports["ward_name_full"].nunique()),
                      "sources": int(reports["source_url"].nunique())}
    return {
        "labels": {"capstone1": {"reports": 67, "wards": 47}, "now": labels_now},
        "features": {"capstone1": len(C.FEATURES_CAPSTONE1), "now": len(C.FEATURES),
                     "added": [{"feature": f, "label": C.FEATURE_LABELS.get(f, f)}
                               for f in C.FEATURES if f not in C.FEATURES_CAPSTONE1]},
        "models": (abl or {}).get("targets"),
        "deployed_now": {k: {"model": t.get("deployed_model"), "cv_roc_auc": t.get("deployed_cv_roc_auc", {}).get("mean")}
                         for k, t in (m_new.get("targets") or {}).items()},
        "hindcast": {"capstone1": _hc(hc_old), "now": _hc(hc_new)},
        "ablation_note": (abl or {}).get("note"),
    }
