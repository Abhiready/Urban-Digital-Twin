"""Event hazard model (physically based) used by the scenario simulator.

Risk for a ward under a scenario = sqrt(susceptibility × hazard)
  * susceptibility — ML probability that the ward is flood-prone (learned from real reported floods)
  * hazard         — how badly this storm overwhelms local drainage, from SCS Curve Number runoff
Both must be high for risk to be high: a vulnerable ward in light rain, or heavy rain on high ground,
both stay low.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ml import config as C


@dataclass
class Scenario:
    rain_24h_mm: float = 100.0
    peak_intensity_mm_hr: float | None = None      # None -> rain_24h_mm * PEAK_HOUR_FRACTION
    urbanization_pct: float = 0.0                   # extra built-up surface, % increase in built-up land
    drain_capacity_mm_hr: float | None = None       # None -> calibrated to the Kirloskar Committee threshold
    peak_fraction: float | None = None              # share of 24-h rain in the peak hour; None -> config
    drain_blockage_pct: float = 0.0                 # silted / choked drains (delayed maintenance), 0–90
    wet_antecedent: bool = False                    # lakes & soil already saturated (AMC-III), like Oct 2020
    reservoir_release: bool = False                 # Osman Sagar / Himayat Sagar gates opened into the Musi
    extra: dict = field(default_factory=dict)

    @property
    def fraction(self) -> float:
        if self.peak_intensity_mm_hr is not None and self.rain_24h_mm > 0:
            return min(self.peak_intensity_mm_hr / self.rain_24h_mm, 1.0)   # the peak hour can't exceed the day's total
        return self.peak_fraction if self.peak_fraction is not None else C.PEAK_HOUR_FRACTION

    @property
    def peak(self) -> float:
        return self.rain_24h_mm * self.fraction


def curve_number(imperv: np.ndarray, wet: bool) -> np.ndarray:
    cn = imperv * C.CN_IMPERVIOUS + (1 - imperv) * C.CN_PERVIOUS
    if wet:  # AMC-III conversion (Chow, Maidment & Mays 1988)
        cn = 23 * cn / (10 + 0.13 * cn)
    return np.clip(cn, 30, 99)


def scs_runoff_mm(p_mm: float, cn: np.ndarray) -> np.ndarray:
    s = 25400.0 / cn - 254.0
    ia = 0.2 * s
    q = np.where(p_mm > ia, (p_mm - ia) ** 2 / (p_mm - ia + s), 0.0)
    return q


def urbanized_features(df: pd.DataFrame, urbanization_pct: float) -> pd.DataFrame:
    """Apply an urban-growth scenario to the feature table (more built-up land & roads, less green)."""
    out = df.copy()
    f = 1 + urbanization_pct / 100.0
    out["built_up_frac"] = (out["built_up_frac"] * f).clip(0, 1)
    out["road_density_km_km2"] = out["road_density_km_km2"] * (1 + 0.5 * urbanization_pct / 100.0)
    out["green_frac"] = (out["green_frac"] / f).clip(0, 1)
    out["imperviousness"] = (out["imperviousness"] + (0.95 - out["imperviousness"]) * (1 - 1 / f)).clip(0, 0.95)
    return out


LAKE_TRIGGER_MM_DRY = 150.0   # ASSUMPTION: 24-h rain at which full tanks start to overtop with dry antecedent soil
LAKE_TRIGGER_MM_WET = 80.0    # ASSUMPTION: same, when tanks are already full (Oct 2020 situation)
MUSI_RAIN_ONLY_MM = 150.0     # ASSUMPTION: local rain alone starts to raise the Musi to its banks


def calibrated_capacity(df: pd.DataFrame, fraction: float) -> float:
    """Drain capacity (mm/hr) at which a median-imperviousness ward starts to overflow at the Kirloskar
    threshold rainfall. Because both sides scale with the peak-hour fraction, overload then reduces to
    'this ward's runoff vs. the median ward's runoff at 120 mm' — the fraction itself cancels out."""
    med_imperv = float(np.median(df["imperviousness"].to_numpy(dtype=float)))
    p = C.KIRLOSKAR_DESIGN_RAIN_MM
    q = scs_runoff_mm(p, curve_number(np.array([med_imperv]), wet=False))[0]
    return max(fraction * p * (q / p), 0.5)


def hazard(df: pd.DataFrame, sc: Scenario, rain_mm: np.ndarray | None = None) -> pd.DataFrame:
    """Per-mechanism hazard (0–1) for every ward: pluvial waterlogging, Musi river, lake/tank breach.

    rain_mm: optional per-ward 24-h rainfall (e.g. interpolated station data); defaults to sc.rain_24h_mm everywhere.
    """
    n = len(df)
    P = np.full(n, float(sc.rain_24h_mm)) if rain_mm is None else np.asarray(rain_mm, dtype=float)
    imperv = df["imperviousness"].to_numpy(dtype=float)
    cn = curve_number(imperv, sc.wet_antecedent)
    s_ = 25400.0 / cn - 254.0
    ia = 0.2 * s_
    q = np.where(P > ia, (P - ia) ** 2 / np.maximum(P - ia + s_, 1e-9), 0.0)
    runoff_coeff = np.where(P > 0, q / np.maximum(P, 1e-9), 0.0)
    frac = sc.fraction
    peak_runoff = P * frac * runoff_coeff
    if sc.drain_capacity_mm_hr is not None:
        cap0 = sc.drain_capacity_mm_hr
    elif C.CALIBRATE_DRAINS:
        # Calibrated once, at the design storm shape: a median ward overflows at the Kirloskar 120 mm/day when
        # the peak hour carries the usual share of the day's rain. A sharper burst (higher peak intensity for the
        # same daily total) then overloads the drains sooner, and a gentler one later.
        cap0 = calibrated_capacity(df, C.PEAK_HOUR_FRACTION)
    else:
        cap0 = C.DRAIN_CAPACITY_MM_HR
    cap = max(cap0 * (1 - min(sc.drain_blockage_pct, 90) / 100.0), 0.2)
    overload = np.maximum(0.0, peak_runoff - cap) / cap

    # 1) Pluvial: runoff exceeding drain capacity, worse in low ground and beside lakes
    low = df["low_lying_frac"].to_numpy(dtype=float)
    near_lake = (df["dist_waterbody_km"].to_numpy(dtype=float) <= C.WATERBODY_BUFFER_KM).astype(float)
    amp = 1 + 0.8 * low + near_lake * (0.4 if sc.wet_antecedent else 0.15)
    h_pluvial = 1 - np.exp(-1.2 * overload * amp)

    # 2) River: Musi banks, driven by reservoir releases (or very heavy local rain)
    d_musi = df["dist_musi_km"].to_numpy(dtype=float)
    closeness = np.clip(1 - d_musi / C.MUSI_BUFFER_KM, 0, 1)
    on_bank = (d_musi <= C.MUSI_BUFFER_KM).astype(float)
    if sc.reservoir_release:
        h_river = on_bank * (0.55 + 0.4 * closeness)
    else:
        h_river = on_bank * closeness * np.clip((P - MUSI_RAIN_ONLY_MM) / MUSI_RAIN_ONLY_MM, 0, 0.5)

    # 3) Lake / tank breach: full tanks upslope overtop once rain passes a trigger
    up_ha = df["upstream_lake_ha_3km"].to_numpy(dtype=float) if "upstream_lake_ha_3km" in df else np.zeros(n)
    trigger = LAKE_TRIGGER_MM_WET if sc.wet_antecedent else LAKE_TRIGGER_MM_DRY
    exceed = np.clip((P - trigger) / trigger, 0, 1)
    h_lake = (1 - np.exp(-up_ha / 30.0)) * exceed

    return pd.DataFrame({
        "ward_key": df["ward_key"].values,
        "rain_mm": P.round(1),
        "curve_number": cn.round(1),
        "runoff_mm": q.round(1),
        "runoff_coeff": runoff_coeff.round(3),
        "peak_runoff_mm_hr": peak_runoff.round(1),
        "effective_drain_capacity_mm_hr": round(cap, 1),
        "drain_overload": overload.round(3),
        "musi_exposed": (on_bank > 0) & sc.reservoir_release,
        "hazard_waterlogging": np.clip(h_pluvial, 0, 1).round(4),
        "hazard_river": np.clip(h_river, 0, 1).round(4),
        "hazard_lake_breach": np.clip(h_lake, 0, 1).round(4),
        "hazard": np.clip(np.maximum.reduce([h_pluvial, h_river, h_lake]), 0, 1).round(4),
    })


MECHANISMS = ("waterlogging", "river", "lake_breach")


def combine(susceptibility: np.ndarray, hz: np.ndarray) -> np.ndarray:
    """Risk = sqrt(susceptibility x hazard). NaN susceptibility means 'physics only': risk = hazard."""
    s = np.asarray(susceptibility, dtype=float)
    h = np.clip(np.asarray(hz, dtype=float), 0, 1)
    return np.where(np.isnan(s), h, np.sqrt(np.clip(np.nan_to_num(s), 0, 1) * h))


def combine_mechanisms(sus: dict[str, np.ndarray], hz: pd.DataFrame) -> tuple[np.ndarray, list[str], dict]:
    """Risk = worst mechanism: each mechanism's susceptibility paired with that mechanism's hazard."""
    per = {m: combine(sus[m], hz[f"hazard_{m}"].to_numpy()) for m in MECHANISMS}
    stack = np.vstack([per[m] for m in MECHANISMS])
    risk = stack.max(axis=0)
    dominant = [MECHANISMS[i] if r > 0 else "none" for i, r in zip(stack.argmax(axis=0), risk)]
    return risk, dominant, per
