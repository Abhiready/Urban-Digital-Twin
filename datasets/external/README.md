# Manual downloads go here

These portals need a browser click (or a login), so the pipeline can't fetch them automatically.
Drop the files in this folder with the names below and re-run `python -m ml.pipeline.run_all`
(it takes seconds once everything else is cached).

| File to save here | Download from | What it switches on |
|---|---|---|
| `hyderabad-rainfall-data.csv` (any name containing "hyderabad" works, CSV or XLSX) | https://data.opencity.in/dataset/hyderabad-rainfall-data | 1901–2021 IMD annual trend chart + ERA5-vs-IMD validation (correlation, bias) |
| `telangana-rainfall-2023.csv` (any name containing "telangana") — add one file per year if you like | https://data.telangana.gov.in/dataset/telangana-rainfall-data-2023 | Recent observed extremes for Hyderabad mandals |

The loaders detect column names automatically and print what they found. If a portal changes its
format and a loader prints "no column detected", open `ml/pipeline/observed_rainfall.py` and add the
new column name.

