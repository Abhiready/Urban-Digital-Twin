"""Loads pipeline outputs (features, per-mechanism predictions, models, SHAP, metrics) for the API."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import joblib
import pandas as pd

from ml import config as C


class DataNotReady(RuntimeError):
    pass


class UnknownTarget(ValueError):
    pass


@dataclass
class Store:
    features: pd.DataFrame | None = None
    predictions: pd.DataFrame | None = None
    geojson: dict | None = None
    metrics: dict | None = None
    rainfall: dict | None = None
    hindcast: dict | None = None
    models: dict = field(default_factory=dict)
    shap: dict = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)

    def load(self) -> "Store":
        self.missing, self.models, self.shap = [], {}, {}
        need = {
            "ward features": C.WARD_FEATURES_CSV, "ward geometry": C.WARDS_OUT_GEOJSON,
            "rainfall stats": C.RAINFALL_STATS_JSON, "metrics": C.METRICS_JSON, "predictions": C.PREDICTIONS_CSV,
        }
        for label, p in need.items():
            if not p.exists():
                self.missing.append(f"{label} ({C.rel(p)})")
        self.features = pd.read_csv(C.WARD_FEATURES_CSV) if C.WARD_FEATURES_CSV.exists() else None
        self.geojson = json.loads(C.WARDS_OUT_GEOJSON.read_text(encoding="utf-8")) if C.WARDS_OUT_GEOJSON.exists() else None
        self.rainfall = json.loads(C.RAINFALL_STATS_JSON.read_text(encoding="utf-8")) if C.RAINFALL_STATS_JSON.exists() else None
        self.metrics = json.loads(C.METRICS_JSON.read_text(encoding="utf-8")) if C.METRICS_JSON.exists() else None
        self.predictions = pd.read_csv(C.PREDICTIONS_CSV) if C.PREDICTIONS_CSV.exists() else None
        hc = C.ARTIFACTS / "hindcast_oct2020.json"
        self.hindcast = json.loads(hc.read_text(encoding="utf-8")) if hc.exists() else None
        if self.metrics and "targets" not in self.metrics:
            self.missing.append("per-mechanism models (re-run `python -m ml.train`)")
        for t in self.targets:
            if C.model_file(t).exists():
                self.models[t] = joblib.load(C.model_file(t))
            else:
                self.missing.append(f"model for {t} ({C.rel(C.model_file(t))})")
            if C.shap_file(t).exists():
                self.shap[t] = json.loads(C.shap_file(t).read_text(encoding="utf-8"))
        return self

    @property
    def ready(self) -> bool:
        return not self.missing

    @property
    def targets(self) -> list[str]:
        return list((self.metrics or {}).get("targets", {}).keys())

    @property
    def default_target(self) -> str | None:
        return (self.metrics or {}).get("default_target")

    def require(self) -> None:
        if not self.ready:
            raise DataNotReady("Pipeline outputs missing: " + ", ".join(self.missing)
                               + ". Run `python -m ml.pipeline.run_all` from the project root.")

    def resolve(self, target: str | None) -> str:
        self.require()
        t = target or self.default_target
        if t not in self.targets:
            raise UnknownTarget(f"Unknown or untrained flood type '{t}'. Available: {', '.join(self.targets)}")
        return t

    def ward_table(self, target: str | None = None) -> pd.DataFrame:
        """Features + every trained mechanism's susceptibility; `susceptibility` = the chosen target."""
        t = self.resolve(target)
        df = self.features.merge(self.predictions.drop(columns=["ward_name", "zone"]), on="ward_key", how="left")
        df["susceptibility"] = df[f"susceptibility_{t}"]
        df["predicted_flood_prone"] = df[f"predicted_{t}"]
        return df


store = Store()
