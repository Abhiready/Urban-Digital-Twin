# 10-week roadmap — status against this codebase

Member A = Abhishek (AI & data), B = Saisuvan (backend & integration), C = Priyanka (frontend & visualisation).

| Week | Goal | Done in repo | Still for the team |
|---|---|---|---|
| 1 | Foundation | Repo structure, boundaries, data pipeline | Literature matrix (15–20 IEEE papers), proposal & architecture slides |
| 2 | Data pipeline | Elevation, OSM, ERA5 fetchers; feature builder; cited labels | **A:** run pipeline, add IMD/Telangana files, EDA notebook on `ward_features.csv`, verify the 3 flagged label rows. **B:** review API. **C:** review dashboard on real data |
| 4 | Review-1 | — | Slides: problem, data, model comparison, live map |
| 5 | Scenario simulation | SCS-CN hazard engine, presets, saved scenarios (SQLite) | **B:** cite the drain-capacity figure; add a scenario-comparison endpoint. **C:** side-by-side scenario compare view |
| 6 | Explainable AI | SHAP per ward and under urban growth; permutation importance | **A:** SHAP summary/beeswarm figures for the report |
| 7 | Complete dashboard | Map, simulator, model and data pages | **C:** polish, mobile check, export map as PNG for the report |
| 8 | Mid review | — | Demo script in `docs/METHODOLOGY.md` |
| 9 | Testing | 16 pytest tests (pipeline, hazard maths, every endpoint) | Postman collection, usability test with 3–5 classmates |
| 10 | Final | — | Report, poster, final slides |

Capstone-II extensions: ward-level storm-drain network (GHMC SWD data), Sentinel-1 SAR flood extents as labels, road-asset risk using the same architecture, PostgreSQL/PostGIS.
