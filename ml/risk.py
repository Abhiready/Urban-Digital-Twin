"""Shared risk logic used by both the API simulator and the October 2020 hindcast.

Minimum-skill rule: a mechanism's ML susceptibility is used only if its cross-validated ROC-AUC is at
least C.MIN_SKILL_ROC_AUC. Otherwise the simulator relies on the physics-based hazard with a neutral prior,
and reports that it did so. This stops a coin-flip model from steering the results.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from ml import config as C
from ml.hazard import MECHANISMS

LAKE_PRIOR = 0.4   # ASSUMPTION: modest prior for wards with lakes upslope when no skilled lake-breach model exists


def peak_fraction(rainfall_stats: dict | None) -> float:
    """Measured median peak-hour share on heavy-rain days (clipped), else the configured assumption."""
    f = (rainfall_stats or {}).get("peak_hour_fraction_heavy_days")
    return float(min(max(f, 0.15), 0.6)) if f else C.PEAK_HOUR_FRACTION


def model_skill(metrics: dict, target: str) -> float | None:
    t = (metrics or {}).get("targets", {}).get(target)
    return float(t["deployed_cv_roc_auc"]["mean"]) if t else None


def gated_susceptibility(df: pd.DataFrame, metrics: dict,
                         urban_delta: Callable[[str], np.ndarray] | None = None,
                         simulator: bool = False) -> tuple[dict, dict]:
    """Per-mechanism susceptibility arrays + a plain-language note on where each came from.

    df must contain susceptibility_<target> columns for trained targets.
    urban_delta(target) -> change in model probability under an urban-growth scenario (optional).

    simulator=True (used by the storm simulator) lets risk span the full 0-1 scale:
      * skilled ML models give *relative* susceptibility (the most flood-prone ward = 1.0), because with
        rare floods (7 of 145 wards for the Musi) the raw probabilities stay low and would cap risk;
      * physics-only mechanisms return NaN, meaning "no susceptibility evidence": combine() then uses the
        storm hazard directly instead of halving it with a neutral 0.5 placeholder.
    simulator=False keeps the original definition used by the October 2020 hindcast.
    """
    sus, source = {}, {}
    for m in MECHANISMS:
        skill = model_skill(metrics, m)
        if skill is not None and skill >= C.MIN_SKILL_ROC_AUC and f"susceptibility_{m}" in df:
            base = df[f"susceptibility_{m}"].to_numpy(dtype=float)
            if urban_delta is not None:
                base = np.clip(base + urban_delta(m), 0, 1)
            if simulator:
                base = np.clip(base / max(float(np.nanmax(base)), 1e-9), 0, 1)
            sus[m] = base
            source[m] = f"ML susceptibility model (cross-validated ROC-AUC {skill:.2f}) combined with the physics hazard."
            continue
        why = (f"ward-level ML scores ROC-AUC {skill:.2f}, below the {C.MIN_SKILL_ROC_AUC} reliability bar" if skill is not None
               else "no model (too few labelled wards)")
        if m == "lake_breach":
            up = df["upstream_lake_ha_3km"].to_numpy(dtype=float) if "upstream_lake_ha_3km" in df else np.zeros(len(df))
            sus[m] = np.full(len(df), np.nan) if simulator else np.where(up >= 1.0, LAKE_PRIOR, 0.0)
            source[m] = f"Physics-based lake model: overtopping of lakes upslope of each ward ({why})."
        else:
            sus[m] = np.full(len(df), np.nan if simulator else C.NEUTRAL_PRIOR)
            source[m] = f"Physics-based drain model: runoff vs. Kirloskar-calibrated drain capacity ({why})."
    return sus, source
