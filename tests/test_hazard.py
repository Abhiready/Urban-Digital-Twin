import numpy as np
import pandas as pd

from ml.hazard import Scenario, calibrated_capacity, combine, curve_number, hazard, scs_runoff_mm, urbanized_features


def _df(n=4):
    return pd.DataFrame({
        "ward_key": [f"w{i}" for i in range(n)],
        "imperviousness": np.linspace(0.2, 0.9, n),
        "low_lying_frac": [0, 0.2, 0.5, 0.9][:n],
        "dist_waterbody_km": [3, 1, 0.3, 0.1][:n],
        "dist_musi_km": [5, 3, 0.8, 0.2][:n],
        "built_up_frac": [0.2, 0.4, 0.6, 0.8][:n],
        "road_density_km_km2": [1, 2, 3, 4][:n],
        "green_frac": [0.4, 0.2, 0.1, 0.02][:n],
        "upstream_lake_ha_3km": [0, 0, 20, 120][:n],
    })


def test_scs_runoff_textbook_value():
    # CN 80, P = 100 mm -> S = 63.5, Ia = 12.7, Q = 87.3^2/150.8 ≈ 50.5 mm
    q = scs_runoff_mm(100, np.array([80.0]))[0]
    assert abs(q - 50.5) < 0.2


def test_no_runoff_below_initial_abstraction():
    assert scs_runoff_mm(5, np.array([70.0]))[0] == 0


def test_wet_antecedent_raises_cn():
    assert curve_number(np.array([0.5]), True)[0] > curve_number(np.array([0.5]), False)[0]


def test_hazard_monotonic_in_rain_and_blockage():
    d = _df()
    h1 = hazard(d, Scenario(rain_24h_mm=60)).hazard.mean()
    h2 = hazard(d, Scenario(rain_24h_mm=200)).hazard.mean()
    h3 = hazard(d, Scenario(rain_24h_mm=200, drain_blockage_pct=50)).hazard.mean()
    assert h1 < h2 < h3


def test_reservoir_release_only_hits_musi_banks():
    d = _df()
    a = hazard(d, Scenario(rain_24h_mm=80)).hazard.values
    b = hazard(d, Scenario(rain_24h_mm=80, reservoir_release=True)).hazard.values
    assert b[0] == a[0] and b[3] > a[3]


def test_urbanization_increases_imperviousness():
    d = _df()
    u = urbanized_features(d, 50)
    assert (u.imperviousness >= d.imperviousness).all() and (u.green_frac <= d.green_frac).all()


def test_lake_breach_needs_rain_above_trigger_and_lakes_upslope():
    d = _df()
    low = hazard(d, Scenario(rain_24h_mm=60, wet_antecedent=True)).hazard_lake_breach.values
    high = hazard(d, Scenario(rain_24h_mm=200, wet_antecedent=True)).hazard_lake_breach.values
    assert low.sum() == 0 and high[0] == 0 and high[3] > high[2] > 0


def test_combine_is_zero_without_hazard():
    assert combine(np.array([0.9]), np.array([0.0]))[0] == 0


def test_drains_calibrated_to_kirloskar_threshold():
    # A ward with the median imperviousness should start to overflow at 120 mm/day, whatever the peak fraction.
    d = _df()
    d["imperviousness"] = 0.55
    for frac in (0.15, 0.3):
        below = hazard(d, Scenario(rain_24h_mm=115, peak_fraction=frac)).drain_overload.max()
        above = hazard(d, Scenario(rain_24h_mm=125, peak_fraction=frac)).drain_overload.min()
        assert below == 0 and above > 0
    assert calibrated_capacity(d, 0.3) > calibrated_capacity(d, 0.15)


def test_per_ward_rain_overrides_scalar():
    d = _df()
    hz = hazard(d, Scenario(rain_24h_mm=100), rain_mm=[50, 100, 200, 300])
    assert list(hz.rain_mm) == [50, 100, 200, 300] and hz.runoff_mm.is_monotonic_increasing


def test_minimum_skill_gate():
    import numpy as np
    from ml import config as C
    from ml.risk import gated_susceptibility
    d = _df()
    for m in ("river", "waterlogging", "lake_breach"):
        d[f"susceptibility_{m}"] = [0.1, 0.2, 0.8, 0.9]
    metrics = {"targets": {"river": {"deployed_cv_roc_auc": {"mean": 0.9}},
                           "waterlogging": {"deployed_cv_roc_auc": {"mean": 0.55}}}}
    sus, src = gated_susceptibility(d, metrics)
    assert list(sus["river"]) == [0.1, 0.2, 0.8, 0.9]                      # skilled -> model used
    assert np.allclose(sus["waterlogging"], C.NEUTRAL_PRIOR)                # weak -> neutral prior
    assert "below" in src["waterlogging"] and "no model" in src["lake_breach"]
