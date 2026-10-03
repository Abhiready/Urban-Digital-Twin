"""One command to rebuild everything from real public data:

    python -m ml.pipeline.run_all            # fetch (cached) + build features + train + explain
    python -m ml.pipeline.run_all --force    # re-download everything

First run needs internet and takes ~15–30 min (Overpass is the slow part). Every response is cached
under datasets/raw/, so later runs are offline and take seconds. Commit datasets/raw/ so teammates
and the demo machine never need to re-download.
"""
from __future__ import annotations

import argparse
import time

from ml.pipeline import boundaries, build_features, fetch_elevation, fetch_osm, fetch_rainfall


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="ignore caches and re-download")
    ap.add_argument("--skip-train", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    steps = [
        ("1/6 Ward & zone boundaries (DataMeet / OSM)", lambda: boundaries.download_if_missing()),
        ("2/6 Terrain elevation (Copernicus DEM via Open-Meteo, SRTM fallback)", lambda: fetch_elevation.run(a.force)),
        ("3/6 Lakes, nalas, green cover, built-up land, roads (OpenStreetMap)", lambda: fetch_osm.run(a.force)),
        ("3b  Lake water-surface elevations (for upslope-lake feature)", lambda: fetch_elevation.run_lakes(a.force)),
        ("4/6 Rainfall 1991–present (ERA5 via Open-Meteo, NASA POWER fallback)", lambda: fetch_rainfall.run(a.force)),
        ("5/6 Build ward feature table", build_features.run),
    ]
    for title, fn in steps:
        print(f"\n== {title}")
        fn()
    if not a.skip_train:
        print("\n== 6/6 Train, evaluate and explain models")
        from ml import train
        train.run()
        print("\n== 7/7 October 2020 hindcast (validate the twin against a real event)")
        from ml import hindcast
        hindcast.run()
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Start the API and dashboard (see README).")


if __name__ == "__main__":
    main()
