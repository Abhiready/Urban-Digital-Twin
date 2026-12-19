"""Central configuration: paths, CRS, API endpoints and model constants.

Every constant that is an *assumption* (not measured data) is marked ASSUMPTION
so it can be cited or tuned in the report.
"""
from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Tests point this at a temporary folder; normally everything lives in the repo.
DATA_ROOT = Path(os.environ.get("UDT_DATA_ROOT", ROOT))

DATASETS = DATA_ROOT / "datasets"
RAW = DATASETS / "raw"
BOUNDARIES = RAW / "boundaries"
OSM_DIR = RAW / "osm"
ELEV_DIR = RAW / "elevation"
RAIN_DIR = RAW / "rainfall"
EXTERNAL = DATASETS / "external"
LABELS = DATASETS / "labels"
PROCESSED = DATASETS / "processed"
ARTIFACTS = DATA_ROOT / "ml" / "artifacts"

WARDS_GEOJSON = BOUNDARIES / "ghmc-wards.geojson"
ZONES_GEOJSON = BOUNDARIES / "ghmc-zones.geojson"
AREA_GEOJSON = BOUNDARIES / "ghmc-area.geojson"
FLOOD_REPORTS_CSV = LABELS / "flood_reports.csv"

WARD_FEATURES_CSV = PROCESSED / "ward_features.csv"
WARDS_OUT_GEOJSON = PROCESSED / "wards.geojson"
RAINFALL_STATS_JSON = PROCESSED / "rainfall_stats.json"

MODEL_FILE = ARTIFACTS / "model.joblib"   # legacy single-model path (unused since per-mechanism models)
METRICS_JSON = ARTIFACTS / "metrics.json"
PREDICTIONS_CSV = ARTIFACTS / "ward_predictions.csv"
SHAP_JSON = ARTIFACTS / "shap_values.json"

DATAMEET_BASE = "https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Hyderabad"

# Projected CRS for distances/areas (UTM zone 44N covers Hyderabad)
CRS_WGS84 = "EPSG:4326"
CRS_METRIC = "EPSG:32644"

# --- Public APIs (no key required) ---------------------------------------
OPEN_METEO_ELEVATION = "https://api.open-meteo.com/v1/elevation"          # Copernicus GLO-90 DEM
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"      # ERA5 / ERA5-Land reanalysis
OPENTOPODATA_SRTM = "https://api.opentopodata.org/v1/srtm90m"            # fallback DEM (SRTM 90 m)
NASA_POWER_DAILY = "https://power.larc.nasa.gov/api/temporal/daily/point"  # fallback rainfall
NASA_POWER_HOURLY = "https://power.larc.nasa.gov/api/temporal/hourly/point"
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
USER_AGENT = "UrbanDigitalTwin-Capstone/1.0 (Woxsen University student project)"

RAIN_START = date(1991, 1, 1)
RAIN_HOURLY_START = date(2001, 1, 1)   # hourly data is heavy; 25 years is enough for 1-hour return levels
RAIN_END = date.today() - timedelta(days=10)   # archive lags a few days

# --- Elevation sampling --------------------------------------------------
ELEV_GRID_SPACING_M = 350
ELEV_MAX_POINTS_PER_WARD = 40

# --- Hazard model constants ----------------------------------------------
CN_IMPERVIOUS = 98          # standard SCS value for paved/roof surfaces
CN_PERVIOUS = 79            # ASSUMPTION: open land, hydrologic soil group C (Deccan red/black soils), fair condition
DRAIN_CAPACITY_MM_HR = 20   # only used if calibration is switched off (CALIBRATE_DRAINS = False)
# Kirloskar Committee: Hyderabad's drainage is grossly inadequate for more than 12 cm of rain in a day
# (reported in Deccan Herald, 25 Sep 2016). Drain capacity is calibrated so that a ward with median
# imperviousness starts to overflow at exactly this rainfall. Source-backed, not a guess.
KIRLOSKAR_DESIGN_RAIN_MM = 120.0
CALIBRATE_DRAINS = True
# A model is used in the simulator only if its cross-validated ROC-AUC clears this bar;
# otherwise the simulator relies on physics (hazard) with a neutral prior and says so.
MIN_SKILL_ROC_AUC = 0.65
NEUTRAL_PRIOR = 0.5
PEAK_HOUR_FRACTION = 0.30   # ASSUMPTION: share of 24-h rain falling in the peak hour for convective storms; check against hourly ERA5
MUSI_BUFFER_KM = 1.0        # wards whose centroid is within this distance of the Musi get reservoir-release exposure
WATERBODY_BUFFER_KM = 0.5

RISK_BANDS = [(0.25, "Low"), (0.50, "Moderate"), (0.75, "High"), (1.01, "Very high")]

FEATURES = [
    "elev_mean_m",
    "rel_elev_m",
    "elev_std_m",
    "low_lying_frac",
    "dist_musi_km",
    "dist_waterbody_km",
    "waterbody_frac_500m",
    "drain_density_km_km2",
    "built_up_frac",
    "road_density_km_km2",
    "green_frac",
    "imperviousness",
    "upstream_lake_ha_3km",
    "rain_p99_daily_mm",
    # Capstone-II street-level proxies (ml/pipeline/street_features.py)
    "culvert_density_per_km2",
    "dist_nala_km",
    "nala_encroach_frac",
    "lake_encroach_frac",
    "lake_density_per_km2",
    "sink_frac",
    "slope_mean_pct",
]

# The Capstone-I feature set, kept so before/after comparisons stay reproducible.
FEATURES_CAPSTONE1 = FEATURES[:14]

# Flood mechanisms. Each gets its own susceptibility model when it has enough labelled wards.
TARGETS = {
    "river": "River flooding (Musi)",
    "waterlogging": "Waterlogging & nala overflow",
    "lake_breach": "Lake / tank breach",
    "any": "All reports pooled",
}
MIN_POSITIVE_WARDS = 6
UPSTREAM_LAKE_RADIUS_KM = 3.0

FEATURE_LABELS = {
    "culvert_density_per_km2": "Road–nala crossings (culverts) per km²",
    "dist_nala_km": "Distance to nearest nala (km)",
    "nala_encroach_frac": "Built-up share along nalas (30 m)",
    "lake_encroach_frac": "Built-up share around lake shores (50 m)",
    "lake_density_per_km2": "Lakes per km²",
    "sink_frac": "Share of ground in natural depressions",
    "slope_mean_pct": "Mean terrain slope (%)",
    "elev_mean_m": "Mean elevation (m)",
    "rel_elev_m": "Elevation vs city median (m)",
    "elev_std_m": "Terrain relief (m, std)",
    "low_lying_frac": "Share of low-lying ground",
    "dist_musi_km": "Distance to Musi river (km)",
    "dist_waterbody_km": "Distance to nearest lake (km)",
    "waterbody_frac_500m": "Lake cover within 500 m",
    "drain_density_km_km2": "Nala / drain density (km per km²)",
    "built_up_frac": "Built-up land share",
    "road_density_km_km2": "Major-road density (km per km²)",
    "green_frac": "Green cover share",
    "imperviousness": "Imperviousness index",
    "upstream_lake_ha_3km": "Lake area upslope within 3 km (ha)",
    "rain_p99_daily_mm": "99th-percentile daily rain (mm)",
}


def ensure_dirs() -> None:
    for d in (BOUNDARIES, OSM_DIR, ELEV_DIR, RAIN_DIR, EXTERNAL, LABELS, PROCESSED, ARTIFACTS):
        d.mkdir(parents=True, exist_ok=True)


def risk_band(score: float) -> str:
    for upper, name in RISK_BANDS:
        if score < upper:
            return name
    return RISK_BANDS[-1][1]


def model_file(target: str) -> Path:
    return ARTIFACTS / f"model_{target}.joblib"


def shap_file(target: str) -> Path:
    return ARTIFACTS / f"shap_{target}.json"


def rel(p: Path) -> str:
    """Short path for log messages."""
    for base in (DATA_ROOT, ROOT):
        try:
            return str(Path(p).relative_to(base))
        except ValueError:
            continue
    return str(p)