"""Loaders for the observed (station/IMD) rainfall files the team downloads manually.

Put the files in datasets/external/ (see datasets/external/README.md). The loaders are tolerant of
column naming because the portals change their exports; they print what they detected.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ml import config as C

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def _norm(c: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


def _read_any(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not read {path}")


def find_files(pattern_words: list[str]) -> list[Path]:
    out = []
    for p in C.EXTERNAL.glob("**/*"):
        if p.suffix.lower() in (".csv", ".xlsx", ".xls") and any(w in p.name.lower() for w in pattern_words):
            out.append(p)
    return sorted(out)


def load_imd_hyderabad() -> pd.DataFrame | None:
    """IMD Hyderabad rainfall 1901–2021 (OpenCity). Returns columns: year, annual_mm (+ monthly if present)."""
    files = find_files(["hyderabad", "imd", "rainfall-data", "rainfall_data"])
    files = [f for f in files if "telangana" not in f.name.lower()]
    if not files:
        return None
    df = _read_any(files[0])
    cols = {_norm(c): c for c in df.columns}
    ycol = next((cols[k] for k in cols if k in ("year", "yr", "years")), None)
    if ycol is None:
        print(f"  [IMD] no 'year' column found in {files[0].name}; columns = {list(df.columns)}")
        return None
    out = pd.DataFrame({"year": pd.to_numeric(df[ycol], errors="coerce")})
    month_cols = []
    for m in MONTHS:
        c = next((cols[k] for k in cols if k.startswith(m)), None)
        if c is not None:
            out[m] = pd.to_numeric(df[c], errors="coerce")
            month_cols.append(m)
    acol = next((cols[k] for k in cols if k in ("annual", "total", "annualrainfall", "annualtotal", "ann")), None)
    if acol is not None:
        out["annual_mm"] = pd.to_numeric(df[acol], errors="coerce")
    elif month_cols:
        out["annual_mm"] = out[month_cols].sum(axis=1, min_count=6)
    else:
        num = [c for c in df.columns if c != ycol and pd.api.types.is_numeric_dtype(df[c])]
        if not num:
            return None
        out["annual_mm"] = pd.to_numeric(df[num[0]], errors="coerce")
    out = out.dropna(subset=["year", "annual_mm"]).astype({"year": int}).sort_values("year")
    print(f"  [IMD] {files[0].name}: {len(out)} years ({out.year.min()}–{out.year.max()}), monthly={bool(month_cols)}")
    return out


def load_telangana_recent() -> pd.DataFrame | None:
    """Telangana Open Data rainfall (2023+). Filters rows for Hyderabad district; returns date/mandal/rain_mm."""
    files = find_files(["telangana"])
    if not files:
        return None
    frames = []
    for f in files:
        df = _read_any(f)
        cols = {_norm(c): c for c in df.columns}
        dist = next((cols[k] for k in cols if "district" in k), None)
        if dist is not None:
            df = df[df[dist].astype(str).str.contains("hyderabad", case=False, na=False)]
        mandal = next((cols[k] for k in cols if "mandal" in k or "station" in k or "location" in k), None)
        dcol = next((cols[k] for k in cols if k in ("date", "rainfalldate", "obsdate", "day")), None)
        rcol = next((cols[k] for k in cols if "rain" in k and "mm" in k), None) or \
            next((cols[k] for k in cols if "rain" in k), None)
        if rcol is None:
            print(f"  [Telangana] {f.name}: no rainfall column detected; columns = {list(df.columns)}")
            continue
        part = pd.DataFrame({
            "date": pd.to_datetime(df[dcol], errors="coerce", dayfirst=True) if dcol else pd.NaT,
            "mandal": df[mandal].astype(str) if mandal else "Hyderabad",
            "rain_mm": pd.to_numeric(df[rcol], errors="coerce"),
            "file": f.name,
        }).dropna(subset=["rain_mm"])
        frames.append(part)
        print(f"  [Telangana] {f.name}: {len(part)} Hyderabad rows")
    return pd.concat(frames, ignore_index=True) if frames else None
