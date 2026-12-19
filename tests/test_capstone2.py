"""Capstone-II Review 1: street-level features, grown label set, plain-English summaries, confidence."""
import pandas as pd
import pytest

from ml import config as C

NEW = ["culvert_density_per_km2", "dist_nala_km", "nala_encroach_frac", "lake_encroach_frac",
       "lake_density_per_km2", "sink_frac", "slope_mean_pct"]
FRACS = ["nala_encroach_frac", "lake_encroach_frac", "sink_frac"]


def test_feature_config_is_consistent():
    assert C.FEATURES_CAPSTONE1 == C.FEATURES[:14]
    assert len(C.FEATURES) - len(C.FEATURES_CAPSTONE1) >= 5, "proposal: at least 5 new ward features"
    assert set(NEW) <= set(C.FEATURES)
    assert all(f in C.FEATURE_LABELS for f in C.FEATURES)


def test_every_feature_has_a_plain_english_phrase():
    from backend.app.insights import PHRASES
    assert set(C.FEATURES) <= set(PHRASES)


def test_street_features_present_and_complete(real_data):
    df = pd.read_csv(C.WARD_FEATURES_CSV)
    for f in NEW:
        assert f in df, f
        assert df[f].notna().all(), f"{f} has missing values"
        assert (df[f] >= 0).all(), f"{f} has negative values"


def test_street_fractions_are_fractions(real_data):
    df = pd.read_csv(C.WARD_FEATURES_CSV)
    for f in FRACS:
        assert df[f].between(0, 1).all(), f


def test_street_features_vary_across_wards(real_data):
    df = pd.read_csv(C.WARD_FEATURES_CSV)
    for f in NEW:
        assert df[f].nunique() > 5, f"{f} is nearly constant, so it cannot help the model"
    assert (df["culvert_density_per_km2"] > 0).sum() >= 10
    assert df["slope_mean_pct"].min() > 0


def test_label_set_grew_to_target():
    r = pd.read_csv(C.FLOOD_REPORTS_CSV)
    assert r["ward_name_full"].nunique() >= 60, "proposal: at least 60 cited flood-labelled wards"
    assert r["source_url"].str.startswith("http").all(), "every report needs a source link"
    assert not r.duplicated(["event", "ward_name_full", "mechanism", "source_url"]).any()
    assert set(r["mechanism"]) <= {"river", "waterlogging", "lake_breach"}


def test_summary_names_the_top_driver():
    from backend.app.insights import summarize
    ex = {"target_label": "Waterlogging & nala overflow", "contributions": [
        {"feature": "imperviousness", "value": 0.82, "shap": 0.12},
        {"feature": "green_frac", "value": 0.30, "shap": -0.03}]}
    s = summarize(ex, {"imperviousness": 0.6, "green_frac": 0.4}, 0.7)
    assert "heavily sealed surface (82%)" in s["text"] and "scores high" in s["text"].lower()
    assert "little green cover" in s["text"]
    assert s["drivers_up"] == ["imperviousness"] and s["drivers_down"] == ["green_frac"]


def test_summary_handles_no_drivers():
    from backend.app.insights import summarize
    s = summarize({"target_label": "River flooding", "contributions": []}, {}, 0.1)
    assert "no single factor" in s["text"].lower()


@pytest.mark.parametrize("auc,level", [(0.92, "High"), (0.70, "Moderate"), (0.55, "Low")])
def test_confidence_follows_the_skill_gate(auc, level):
    from backend.app.insights import confidence
    metrics = {"targets": {"river": {"deployed_cv_roc_auc": {"mean": auc}, "deployed_model": "RF",
                                     "models": {"RF": {"spatial_cv_leave_one_zone_out": {"roc_auc": auc}}}}}}
    table = pd.DataFrame({f: [0.0, 1.0, 2.0, 3.0] for f in C.FEATURES})
    row = {f: 1.5 for f in C.FEATURES}
    assert confidence(metrics, "river", row, table)["level"] == level


def test_confidence_without_a_model_is_low():
    from backend.app.insights import confidence
    out = confidence({"targets": {}}, "river", {}, pd.DataFrame())
    assert out["level"] == "Low" and out["skill"] is None


def test_ward_detail_has_summary_and_confidence(client):
    key = client.get("/api/wards").json()["features"][0]["properties"]["ward_key"]
    d = client.get(f"/api/wards/{key}").json()
    assert d["summary"]["text"]
    assert d["confidence"]["level"] in {"High", "Moderate", "Low"}
    assert all(f in d["ward"] for f in NEW)


def test_progress_endpoint(client):
    p = client.get("/api/progress").json()
    assert p["labels"]["now"]["wards"] >= 60
    assert p["features"]["now"] == len(C.FEATURES)
    assert len(p["features"]["added"]) >= 5