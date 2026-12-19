"""FastAPI backend — run from the project root:
    uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
Docs at http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import math
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ml import config as C
from ml.pipeline.labels import reports_for

from . import db, insights, services
from .schemas import SaveScenarioIn, ScenarioIn
from .store import DataNotReady, UnknownTarget, store

@asynccontextmanager
async def lifespan(_: FastAPI):
    store.load()
    yield


app = FastAPI(title="Urban Digital Twin — Hyderabad Flood Risk API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(DataNotReady)
def _not_ready(_: Request, exc: DataNotReady):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(UnknownTarget)
def _bad_target(_: Request, exc: UnknownTarget):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


def _clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


@app.get("/api/health")
def health():
    return {"status": "ok", "data_ready": store.ready, "missing": store.missing}


@app.post("/api/reload")
def reload():
    store.load()
    return health()


@app.get("/api/targets")
def targets():
    store.require()
    m = store.metrics
    return {"default": m["default_target"],
            "min_skill_roc_auc": C.MIN_SKILL_ROC_AUC,
            "trained": [{"id": t, "label": m["targets"][t]["label"], "n_positive": m["targets"][t]["n_positive"],
                         "cv_roc_auc": m["targets"][t]["deployed_cv_roc_auc"],
                         "used_in_simulator": m["targets"][t]["deployed_cv_roc_auc"]["mean"] >= C.MIN_SKILL_ROC_AUC}
                        for t in store.targets],
            "skipped": [{"id": t, "label": C.TARGETS[t], "reason": r} for t, r in m.get("skipped", {}).items()]}


@app.get("/api/wards")
def wards(target: str | None = None):
    t = store.ward_table(target).set_index("ward_key")
    gj = {"type": "FeatureCollection", "features": []}
    keep = ["ward_no", "ward_name", "zone", "susceptibility", "predicted_flood_prone", "flood_reported",
            "n_events", "mechanisms", "area_km2", "elev_mean_m", "dist_musi_km", "imperviousness"]
    for f in store.geojson["features"]:
        k = f["properties"]["ward_key"]
        if k not in t.index:
            continue
        props = {"ward_key": k, **{c: _clean(t.at[k, c].item() if hasattr(t.at[k, c], "item") else t.at[k, c]) for c in keep}}
        gj["features"].append({"type": "Feature", "geometry": f["geometry"], "properties": props})
    gj["target"] = store.resolve(target)
    return gj


@app.get("/api/wards/{ward_key}")
def ward_detail(ward_key: str, target: str | None = None):
    t = store.ward_table(target)
    row = t[t["ward_key"] == ward_key]
    if row.empty:
        raise HTTPException(404, f"Unknown ward {ward_key}")
    r = {k: _clean(v) for k, v in row.iloc[0].to_dict().items()}
    city = {f: _clean(float(t[f].median())) for f in C.FEATURES}
    ex = services.explain(ward_key, target)
    tgt = ex["target"]
    return {"ward": r, "city_median": city, "feature_labels": C.FEATURE_LABELS,
            "reports": reports_for(r["ward_name_full"]), "explanation": ex,
            "summary": insights.summarize(ex, city, r.get("susceptibility")),
            "confidence": insights.confidence(store.metrics, tgt, r, t),
            "susceptibility_by_target": {k: _clean(r.get(f"susceptibility_{k}")) for k in store.targets}}


@app.get("/api/explain/{ward_key}")
def explain(ward_key: str, target: str | None = None, urbanization_pct: float = Query(0, ge=0, le=200)):
    try:
        return services.explain(ward_key, target, urbanization_pct)
    except KeyError:
        raise HTTPException(404, f"Unknown ward {ward_key}")


@app.get("/api/model")
def model():
    store.require()
    return store.metrics


@app.post("/api/simulate")
def simulate(params: ScenarioIn):
    return services.simulate(params.model_dump())


@app.get("/api/scenarios/presets")
def scenario_presets():
    store.require()
    return services.presets()


@app.get("/api/scenarios")
def list_scenarios():
    return db.list_all()


@app.post("/api/scenarios", status_code=201)
def save_scenario(body: SaveScenarioIn):
    res = services.simulate(body.params.model_dump())
    sid = db.save(body.name, body.params.model_dump(), res["summary"])
    return db.get(sid)


@app.get("/api/scenarios/{sid}")
def get_scenario(sid: int):
    s = db.get(sid)
    if not s:
        raise HTTPException(404, "Scenario not found")
    return s


@app.delete("/api/scenarios/{sid}", status_code=204)
def delete_scenario(sid: int):
    if not db.delete(sid):
        raise HTTPException(404, "Scenario not found")


@app.get("/api/progress")
def progress():
    """Capstone-I baseline vs the current build (labels, features, model skill, hindcast)."""
    return insights.progress()


@app.get("/api/hindcast")
def hindcast():
    store.require()
    if not store.hindcast:
        raise HTTPException(404, "No hindcast yet: add datasets/external/oct2020_station_rainfall.csv and re-run the pipeline.")
    return store.hindcast


@app.get("/api/rainfall")
def rainfall():
    store.require()
    return store.rainfall


def _report_stats() -> str:
    import pandas as pd
    if not C.FLOOD_REPORTS_CSV.exists():
        return ""
    r = pd.read_csv(C.FLOOD_REPORTS_CSV)
    return f"{len(r)} reports, {r['ward_name_full'].nunique()} wards"


@app.get("/api/sources")
def sources():
    elev_src_file = C.ELEV_DIR / "source.txt"
    elev_src = elev_src_file.read_text(encoding="utf-8").strip() if elev_src_file.exists() else "Copernicus GLO-90 DEM via Open-Meteo"
    rain_src = (store.rainfall or {}).get("source") or "ERA5 reanalysis via Open-Meteo"
    ext = sorted(str(p.relative_to(C.EXTERNAL)) for p in C.EXTERNAL.glob("**/*") if p.is_file() and p.name != "README.md")
    return {
        "datasets": [
            {"name": "GHMC ward & zone boundaries", "provider": "DataMeet Municipal Spatial Data (from OpenStreetMap)",
             "url": "https://github.com/datameet/Municipal_Spatial_Data/tree/master/Hyderabad", "kind": "real", "used_for": "Spatial units (145 wards)"},
            {"name": "Terrain elevation", "provider": elev_src,
             "url": "https://www.opentopodata.org/datasets/srtm/" if "SRTM" in elev_src else "https://open-meteo.com/en/docs/elevation-api", "kind": "real", "used_for": "Low-lying ground, relief"},
            {"name": "Lakes, nalas, rivers, green cover, built-up land, roads", "provider": "OpenStreetMap via Overpass API",
             "url": "https://www.openstreetmap.org", "kind": "real", "used_for": "Hydrology & imperviousness features"},
            {"name": "Street-level drain & lake-bund proxies", "provider": "Derived from OpenStreetMap nalas, lakes, roads, built-up land and the DEM grid",
             "url": "https://www.openstreetmap.org", "kind": "derived",
             "used_for": "Culvert crossings, nala & lake-shore encroachment, depressions, slope (stand-in for GHMC drain data)"},
            {"name": "Daily & hourly rainfall 1991–present", "provider": rain_src,
             "url": "https://power.larc.nasa.gov/" if "NASA" in rain_src else "https://open-meteo.com/en/docs/historical-weather-api", "kind": "real (reanalysis)", "used_for": "Climatology, return periods, scenario presets"},
            {"name": "Hyderabad rainfall 1901–2021", "provider": "IMD via OpenCity",
             "url": "https://data.opencity.in/dataset/hyderabad-rainfall-data", "kind": "real (observed)", "used_for": "Long-term trend & ERA5 validation"},
            {"name": "Telangana rainfall 2023–2025", "provider": "Telangana Open Data Portal",
             "url": "https://data.telangana.gov.in/dataset/telangana-rainfall-data-2023", "kind": "real (observed)", "used_for": "Recent observed extremes"},
            {"name": "Station rainfall, 13 Oct 2020", "provider": "TSDPS automatic weather stations via Telangana Today; IMD via The Watchers",
             "url": "https://telanganatoday.com/hyderabad-witnesses-heavy-rainfall-with-record-26-9-cm-at-hayathnagar", "kind": "real (observed)",
             "used_for": "October 2020 hindcast"},
            {"name": "Reported flood events 2016–2026", "provider": f"RMSI advisory, news reports (cited per row): {_report_stats()}",
             "url": "datasets/labels/flood_reports.csv", "kind": "real (reported)", "used_for": "Training labels, tagged by flood mechanism"},
        ],
        "external_files_present": ext,
        "assumptions": {"curve_number_pervious": C.CN_PERVIOUS,
                        "drain_capacity": (f"calibrated so a typical ward overflows above {C.KIRLOSKAR_DESIGN_RAIN_MM:.0f} mm/day "
                                           "(Kirloskar Committee)" if C.CALIBRATE_DRAINS else f"{C.DRAIN_CAPACITY_MM_HR} mm/hr"),
                        "peak_hour_fraction": C.PEAK_HOUR_FRACTION, "musi_buffer_km": C.MUSI_BUFFER_KM,
                        "min_skill_roc_auc": C.MIN_SKILL_ROC_AUC},
    }