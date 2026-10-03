# Data sources and licences

| Dataset | Provider | Access | Licence | Cached at |
|---|---|---|---|---|
| GHMC ward/zone/area boundaries | DataMeet Municipal Spatial Data (from OpenStreetMap) | Bundled; auto-download if missing | ODbL | `datasets/raw/boundaries/` |
| Copernicus GLO-90 DEM elevation | Open-Meteo Elevation API | `ml/pipeline/fetch_elevation.py` | Copernicus DEM licence (free, attribution) | `datasets/raw/elevation/` |
| Lakes, waterways, green areas, built-up land use, major roads | OpenStreetMap via Overpass API | `ml/pipeline/fetch_osm.py` | ODbL | `datasets/raw/osm/` |
| ERA5 daily & hourly precipitation 1991–present | ECMWF / Copernicus via Open-Meteo Historical API | `ml/pipeline/fetch_rainfall.py` | CC BY 4.0 | `datasets/raw/rainfall/` |
| Hyderabad rainfall 1901–2021 | IMD via OpenCity — https://data.opencity.in/dataset/hyderabad-rainfall-data | Manual | See portal | `datasets/external/` |
| Telangana rainfall 2023–2025 | Telangana Open Data Portal — https://data.telangana.gov.in/dataset/telangana-rainfall-data-2023 | Manual | Telangana Open Data licence | `datasets/external/` |
| Flood event reports 2016–2025 | RMSI advisory; Deccan Herald; Telangana Today; Gulf News; ETV Bharat; The South First | Compiled by the team, URL per row | Facts with citation | `datasets/labels/flood_reports.csv` |

**Attribution line for slides/report:** "Map data © OpenStreetMap contributors (ODbL). Elevation: Copernicus GLO-90 DEM. Rainfall: ERA5 (Copernicus Climate Change Service) via Open-Meteo; IMD via OpenCity; Telangana Open Data Portal."

## Adding more flood reports

More labels make the model better. To add one, append a row to `flood_reports.csv`:

* `ward_name_full` must match a ward exactly as in the boundary file (e.g. `Ward 68 Tolichowki`); the pipeline stops with a clear error if it doesn't.
* Use `mapping = ward-name` when the report names the ward's locality, `locality-in-ward` (and `needs_verification = yes`) when you mapped a colony to its ward.
* Good sources: GHMC/HYDRAA press releases, the GHMC list of vulnerable/water-logging points, NRSC flood maps, newspaper reports with locality names.

Then run `python -m ml.pipeline.run_all` (seconds, everything else is cached).
