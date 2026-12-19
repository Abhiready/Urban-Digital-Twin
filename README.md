# Flood Twin: an Urban Digital Twin for Hyderabad flood risk

Flood Twin is a decision-support platform for the 145 wards of the Greater Hyderabad Municipal Corporation (GHMC).
It answers two questions for city planners:

1. **Which wards are flood-prone, and why?** Machine-learning models trained on cited flood reports, explained ward by ward with SHAP.
2. **What happens if a storm of X mm hits?** A physically based simulator (SCS Curve Number runoff vs. storm-drain capacity, lake overtopping, Musi reservoir releases) that updates the city map live.

Everything is built from **real, public, cited data**: no synthetic datasets. One command rebuilds it all.

![Ward map: river-flood susceptibility along the Musi](docs/images/01-ward-map-river.png)

---

## Highlights

- **Separate models for separate causes.** River flooding, waterlogging and lake/tank breaches have different drivers, so each gets its own model. Pooling them hides the signal (ROC-AUC 0.61); separating them reveals a strong river-flood model (ROC-AUC 0.93).
- **Strict, honest evaluation.** 145 wards is a small dataset, so every score comes from wards the model never trained on: 10× repeated cross-validation plus a test where a whole zone of the city is held out.
- **ML only where it earns it.** The simulator uses an ML model only if its cross-validated ROC-AUC is at least 0.65. Elsewhere it uses the physics-based hazard model.
- **Engineering grounded in a real source.** Drain capacity is calibrated to the Kirloskar Committee finding that Hyderabad's drainage is inadequate beyond 12 cm of rain a day.
- **Validated against a real event.** An October 2020 hindcast runs the twin on observed station rainfall and compares it with the wards that actually flooded.
- **Street-level proxies.** Seven features stand in for GHMC's unpublished drain map: road–nala crossings (culverts), distance to the nearest nala, buildings crowding nalas and lake shores, lakes per km², natural hollows and slope.
- **Explainable, with a confidence level.** Every ward shows its cited flood history, a plain-English summary of what pushes its score up or down, and a High / Moderate / Low confidence badge based on measured model skill.

## Screenshots

| | |
|---|---|
| ![Ward detail with SHAP explanation](docs/images/02-ward-detail-shap.png) | ![Storm simulator: October 2020 replay](docs/images/03-simulator-oct2020.png) |
| **Ward detail:** flood history with sources, and why the model rates it this way | **Storm simulator:** October 2020 replay with lakes full and reservoir gates open |
| ![Simulator with choked drains](docs/images/04-simulator-drains-choked.png) | ![Model quality page](docs/images/05-model-quality.png) |
| **Drain maintenance scenario:** a 25-year storm with lakes full and drains partly choked | **Model quality:** results by flood type, SHAP and ROC curves |
| ![October 2020 validation](docs/images/06-validation-oct2020.png) | ![Data and rainfall page](docs/images/07-data-rainfall.png) |
| **Validation:** the twin vs. the wards reported flooded in October 2020 | **Data & rainfall:** sources, 35-year rainfall record, return periods |

## Results

**Susceptibility models** (scores on wards not seen in training):

| Flood type | Labelled wards | ROC-AUC (CV) | ROC-AUC, unseen zone | Used in simulator |
|---|---|---|---|---|
| River flooding (Musi) | 9 | **0.93 ± 0.11** | **0.86** | ML model |
| Waterlogging & nala overflow | 46 | 0.55 ± 0.08 | 0.55 | Physics model |
| Lake / tank breach | 16 | 0.50 ± 0.15 | 0.40 | Physics model |
| All reports pooled | 62 | 0.61 ± 0.09 | 0.60 | Comparison only |

**October 2020 hindcast** (14 weather stations, 111–267 mm per ward; 20 wards reported flooded):

| Ranking | ROC-AUC | Reported wards in its top 20 |
|---|---|---|
| Digital twin (station rain + ML + physics) | **0.62** | 2 |
| Physics only (no labels used) | 0.60 | 4 |
| Rainfall amount only | 0.56 | 5 |
| Random ranking | 0.50 | about 2.8 |

**Capstone-II progress (Review 1).** Compared with Capstone-I: cited flood reports 67 → 82, labelled wards 47 → 62, ward features 14 → 21. Cross-validated ROC-AUC, Capstone-I → now: river 0.89 → 0.93, waterlogging 0.54 → 0.55, lake breach 0.54 → 0.50, pooled 0.59 → 0.61. The extra reports alone lowered three of the four scores; the new street-level features then raised every one. The hindcast twin moved from 0.46 to 0.62 and now ranks above physics-only.

**What this shows.** River flooding is well explained by terrain and distance to the Musi. Waterlogging and tank breaches are driven by street-level drains and the condition of individual lake bunds, which ward-level public data cannot capture, and the October 2020 hindcast confirms it. Street-level drain and lake-bund data is the identified next step (Capstone-II).

## Data (all real and public)

| Data | Source | Used for |
|---|---|---|
| GHMC ward & zone boundaries | DataMeet (from OpenStreetMap) | 145 ward units |
| Terrain elevation | Copernicus GLO-90 DEM via Open-Meteo (SRTM fallback) | Low-lying ground, relief, lake levels |
| Lakes, nalas, Musi, green cover, built-up land, roads | OpenStreetMap via Overpass | Hydrology and imperviousness features |
| Daily & hourly rainfall 1991–present | ERA5 reanalysis via Open-Meteo (NASA POWER fallback) | Climatology, return periods, presets |
| Station rainfall, 13 Oct 2020 | TSDPS weather stations (via Telangana Today); IMD (via The Watchers) | October 2020 hindcast |
| Hyderabad rainfall 1901–2021 (optional) | IMD via OpenCity | Long-term trend, ERA5 check |
| Telangana rainfall 2023–2025 (optional) | Telangana Open Data Portal | Recent observed extremes |
| Flood reports 2016–2026 | 82 reports covering 62 wards, from 13 sources (RMSI, GHMC list, HYDRAA, Deccan Herald, Telangana Today, The Hindu/inkl, Siasat and others), **each row cited with its URL** | Training labels, tagged by flood cause |

Full details: [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) · Methods: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md)

## Tech stack

**ML & data:** Python, pandas, GeoPandas, scikit-learn, XGBoost, SHAP · **Backend:** FastAPI, SQLite · **Frontend:** React, Vite, Leaflet, Chart.js · **Testing:** pytest (40 tests on the real outputs)

---

## Run it locally (Windows)

Requirements: Python 3.10+, Node.js 18+, Git.

```powershell
git clone https://github.com/<your-username>/Urban-Digital-Twin.git
cd Urban-Digital-Twin

# Backend + ML
python -m venv backend/.venv
.\backend\.venv\Scripts\Activate.ps1      # PowerShell blocked? run: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
pip install -r backend/requirements.txt
```

The processed data and trained models are committed, so the app runs immediately. To rebuild everything from the original sources (first run needs internet, about 15–30 minutes; later runs use the cache):

```powershell
python -m ml.pipeline.run_all
```

Start the app in two terminals from the project root:

```powershell
# Terminal 1: API on http://127.0.0.1:8000  (docs at /docs)
.\backend\.venv\Scripts\Activate.ps1
uvicorn backend.app.main:app --reload --reload-dir backend/app --reload-dir ml --host 127.0.0.1 --port 8000

# Terminal 2: dashboard on http://localhost:5173
cd frontend
npm install
npm run dev
```

Tests: `python -m pytest -q`

## Project structure

```
Urban-Digital-Twin/
├── backend/app/          FastAPI API: routes, simulation service, SQLite saved scenarios
├── ml/
│   ├── pipeline/         data fetchers (DEM, OSM, rainfall), labels, feature builder, run_all
│   ├── train.py          one model per flood type, repeated + spatial cross-validation, SHAP
│   ├── hazard.py         SCS-CN runoff, Kirloskar-calibrated drains, Musi and lake hazards
│   ├── risk.py           minimum-skill rule shared by simulator and hindcast
│   ├── hindcast.py       October 2020 validation
│   └── artifacts/        trained models, metrics, SHAP values, hindcast results
├── datasets/
│   ├── raw/              cached downloads (boundaries, DEM samples, OSM layers, rainfall)
│   ├── labels/           flood_reports.csv: cited reports tagged by flood cause
│   ├── external/         station rainfall for Oct 2020; optional IMD/Telangana files
│   └── processed/        ward feature table, ward geometry, rainfall statistics
├── frontend/             React dashboard (map, simulator, model quality, data)
├── docs/                 methodology, data sources, roadmap, screenshots
└── tests/                pytest suite
```

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/wards?target=` | Ward map with susceptibility for a flood type |
| `GET /api/wards/{ward_key}` | Features, cited reports, SHAP explanation |
| `POST /api/simulate` | Run a storm scenario for all wards |
| `GET /api/scenarios/presets` | Return-period storms and the October 2020 replay |
| `GET /api/model` · `GET /api/targets` | Metrics per flood type |
| `GET /api/hindcast` | October 2020 validation |
| `GET /api/rainfall` · `GET /api/sources` | Rainfall statistics, data provenance |

## Limitations

- Flood labels come from official and news reports; some flooded wards are missing from them.
- Ward-level public data cannot see drain condition or lake-bund strength, which drive waterlogging and tank breaches.
- The ward map is the 150-ward GHMC map (145 wards in OpenStreetMap). GHMC was re-delimited into 300 wards in December 2025 and split into three corporations in February 2026; no machine-readable boundary file for the new wards is published yet.

## Next steps

Official GHMC storm-drain network and geolocated HYDRAA waterlogging points, a best-fix recommender, PDF ward reports, a road-infrastructure risk layer, a live-rainfall forecast preset, and the new 300-ward boundaries.

## Acknowledgements

Map data © OpenStreetMap contributors (ODbL). Elevation: Copernicus GLO-90 DEM. Rainfall: ERA5 (Copernicus Climate Change Service) via Open-Meteo; TSDPS; IMD. Ward boundaries: DataMeet.
