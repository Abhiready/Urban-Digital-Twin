"""Tests run against the REAL pipeline outputs in datasets/processed and ml/artifacts.

No fake or synthetic data is generated. If the pipeline has not been run yet, data tests are skipped
with a clear message (formula tests in test_hazard.py still run).
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def real_data():
    from ml import config as C
    needed = [C.WARD_FEATURES_CSV, C.WARDS_OUT_GEOJSON, C.RAINFALL_STATS_JSON, C.METRICS_JSON, C.PREDICTIONS_CSV]
    missing = [C.rel(p) for p in needed if not p.exists()]
    if missing:
        pytest.skip("Real pipeline outputs missing (" + ", ".join(missing) + "). Run `python -m ml.pipeline.run_all` first.")
    return C


@pytest.fixture(scope="session")
def client(real_data):
    from fastapi.testclient import TestClient
    from backend.app.main import app
    with TestClient(app) as c:
        if not c.get("/api/health").json()["data_ready"]:
            pytest.skip("Backend reports data not ready; re-run the pipeline.")
        yield c
