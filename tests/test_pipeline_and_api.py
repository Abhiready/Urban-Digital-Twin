"""Checks on the real pipeline outputs and every API endpoint (no fake data)."""
import json

import pandas as pd


def test_labels_are_cited_and_match_wards(real_data):
    from ml.pipeline.boundaries import load_wards
    from ml.pipeline.labels import load_reports, ward_labels
    rep = load_reports()
    assert rep["source_url"].str.startswith("http").all(), "every report needs a source URL"
    assert set(rep["mechanism"]) <= {"river", "waterlogging", "lake_breach"}
    ward_labels(load_wards())  # raises if a report names a ward that doesn't exist


def test_feature_table(real_data):
    C = real_data
    df = pd.read_csv(C.WARD_FEATURES_CSV)
    assert len(df) == df["ward_key"].nunique() >= 140
    assert df[C.FEATURES].notna().all().all()
    assert df["imperviousness"].between(0, 1).all()
    assert df["elev_mean_m"].between(400, 700).all(), "Hyderabad sits roughly 450–650 m above sea level"
    assert df["dist_musi_km"].min() < 1, "some wards must lie on the Musi"
    for col in ("label_any", "label_river", "label_waterlogging", "label_lake_breach"):
        assert set(df[col].unique()) <= {0, 1}
    assert (df["label_any"] >= df[["label_river", "label_waterlogging", "label_lake_breach"]].max(axis=1)).all()


def test_metrics_written(real_data):
    C = real_data
    m = json.loads(C.METRICS_JSON.read_text())
    assert m["targets"], "at least one flood type must be trained"
    for t, r in m["targets"].items():
        assert t in C.TARGETS
        assert r["deployed_model"] in ("Random Forest", "XGBoost", "Gradient Boosting") and len(r["models"]) == 4
        assert C.model_file(t).exists() and C.shap_file(t).exists()


def test_health_and_wards(client):
    gj = client.get("/api/wards").json()
    assert len(gj["features"]) >= 140
    assert all(0 <= f["properties"]["susceptibility"] <= 1 for f in gj["features"])


def test_targets_and_bad_target(client):
    t = client.get("/api/targets").json()
    ids = [x["id"] for x in t["trained"]]
    assert t["default"] in ids
    for tid in ids:
        assert client.get("/api/wards", params={"target": tid}).json()["target"] == tid
    assert client.get("/api/wards", params={"target": "nonsense"}).status_code == 400


def test_ward_detail_has_shap_and_reports(client, real_data):
    key = client.get("/api/wards").json()["features"][0]["properties"]["ward_key"]
    r = client.get(f"/api/wards/{key}").json()
    assert len(r["explanation"]["contributions"]) == len(real_data.FEATURES)
    reported = pd.read_csv(real_data.WARD_FEATURES_CSV).query("flood_reported == 1")["ward_key"].iloc[0]
    rr = client.get(f"/api/wards/{reported}").json()
    assert rr["reports"] and all(x["mechanism"] and x["source_url"] for x in rr["reports"])


def test_simulate_scales_with_rain(client):
    lo = client.post("/api/simulate", json={"rain_24h_mm": 40}).json()["summary"]["mean_risk"]
    res = client.post("/api/simulate", json={"rain_24h_mm": 220, "wet_antecedent": True, "reservoir_release": True}).json()
    assert res["summary"]["mean_risk"] > lo
    assert set(res["summary"]["high_by_mechanism"]) == {"waterlogging", "river", "lake_breach"}
    assert {"risk_river", "risk_waterlogging", "risk_lake_breach", "dominant"} <= set(res["wards"][0])


def test_explain_under_urbanization(client):
    key = client.get("/api/wards").json()["features"][0]["properties"]["ward_key"]
    assert client.get(f"/api/explain/{key}", params={"urbanization_pct": 40}).json()["urbanization_pct"] == 40


def test_scenario_crud_and_presets(client):
    assert any(p["id"] == "oct2020" for p in client.get("/api/scenarios/presets").json())
    s = client.post("/api/scenarios", json={"name": "pytest", "params": {"rain_24h_mm": 150}}).json()
    assert client.get(f"/api/scenarios/{s['id']}").status_code == 200
    assert client.delete(f"/api/scenarios/{s['id']}").status_code == 204


def test_other_endpoints(client):
    assert "return_levels_1day_mm" in client.get("/api/rainfall").json()
    assert client.get("/api/model").json()["n_wards"] >= 140
    kinds = {d["kind"] for d in client.get("/api/sources").json()["datasets"]}
    assert not any("synthetic" in k for k in kinds)
    assert client.get("/api/wards/nope").status_code == 404


def test_targets_report_simulator_use(client):
    t = client.get("/api/targets").json()
    for x in t["trained"]:
        assert x["used_in_simulator"] == (x["cv_roc_auc"]["mean"] >= t["min_skill_roc_auc"])


def test_hindcast(client, real_data):
    r = client.get("/api/hindcast")
    if r.status_code == 404:
        import pytest
        pytest.skip("hindcast not run (station rainfall file missing)")
    h = r.json()
    assert h["truth"]["n_flooded"] > 0 and len(h["wards"]) >= 140
    assert all(0 <= x["roc_auc"] <= 1 for x in h["results"])
    assert h["rainfall"]["stations_used"], "hindcast must use real station rainfall"
