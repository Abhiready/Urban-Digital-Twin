"""Ward-level flood labels from cited, real event reports (datasets/labels/flood_reports.csv)."""
from __future__ import annotations

import pandas as pd

from ml import config as C


def load_reports() -> pd.DataFrame:
    df = pd.read_csv(C.FLOOD_REPORTS_CSV, dtype=str).fillna("")
    df["ward_name_full"] = df["ward_name_full"].str.strip()
    return df


def ward_labels(wards: pd.DataFrame, include_unverified: bool = True) -> pd.DataFrame:
    rep = load_reports()
    if not include_unverified:
        rep = rep[rep["needs_verification"].str.lower() != "yes"]
    unknown = sorted(set(rep["ward_name_full"]) - set(wards["ward_name_full"]))
    if unknown:
        raise ValueError(f"flood_reports.csv references wards not in the boundary file: {unknown}")
    agg = rep.groupby("ward_name_full").agg(n_reports=("event", "size"), n_events=("event", "nunique"),
                                            events=("event", lambda s: "; ".join(sorted(set(s)))),
                                            mechanisms=("mechanism", lambda s: "; ".join(sorted(set(s))))).reset_index()
    out = wards[["ward_key", "ward_name_full"]].merge(agg, on="ward_name_full", how="left")
    out["n_reports"] = out["n_reports"].fillna(0).astype(int)
    out["n_events"] = out["n_events"].fillna(0).astype(int)
    out["events"] = out["events"].fillna("")
    out["mechanisms"] = out["mechanisms"].fillna("")
    out["flood_reported"] = (out["n_reports"] > 0).astype(int)
    out["label_any"] = out["flood_reported"]
    for mech in ("river", "waterlogging", "lake_breach"):
        out[f"label_{mech}"] = out["mechanisms"].str.contains(mech).astype(int)
    return out[["ward_key", "flood_reported", "n_reports", "n_events", "events", "mechanisms",
                "label_any", "label_river", "label_waterlogging", "label_lake_breach"]]


def reports_for(ward_name_full: str) -> list[dict]:
    rep = load_reports()
    return rep[rep["ward_name_full"] == ward_name_full].to_dict(orient="records")
