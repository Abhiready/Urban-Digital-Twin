# Methodology

## Problem framing

The proposal allowed narrowing the digital twin to one infrastructure domain; we chose **urban flooding**, the hazard with the best public data and the clearest recent impact (October 2020: over 100 deaths regionally, about $1.23 B in damage).

The platform separates two things that are often blurred:

| | Question | Method | Changes with the storm? |
|---|---|---|---|
| **Susceptibility** | Is this ward the kind of place that floods? | ML classifier trained on reported floods | Only through urban growth |
| **Hazard** | How badly does *this* storm overwhelm the drains here? | SCS Curve Number runoff vs drain capacity | Yes |
| **Risk** | Combined | `sqrt(susceptibility × hazard)` | Yes |

The geometric mean means both have to be high: a low-lying ward in light rain stays low, and so does high ground in a cloudburst.

## Spatial unit

**Boundary vintage.** Two reorganisations happened after most of the flood events in this study:
* **December 2025:** GHMC was re-delimited from 150 to 300 wards in 12 zones and 60 circles (final notification 25 Dec 2025).
* **11 February 2026:** GHMC was split into three corporations: GHMC, Malkajgiri (MMC) and Cyberabad (CMC).

This project uses the earlier 150-ward map (145 wards in OSM) because almost every flood event in the label set
(2016–2025) happened under it. As of October 2026 no machine-readable boundary file for the 300 wards or the three new
corporations has been published (GHMC released map images/PDFs; open datasets such as DataMeet and Bharatlas still
carry the 145/150-ward map). When one is published, re-run the pipeline with the new boundary file.

145 GHMC wards from DataMeet (OpenStreetMap admin_level 10). Six wards (3, 4, 11, 13, 31, 113) are missing from OSM; OSM has two wards numbered 37, so wards are keyed as `w037-rein-bazar` / `w037-kurmaguda`.

## Features (13)

| Group | Feature | How it's computed |
|---|---|---|
| Terrain | mean elevation, elevation vs city median, relief (std), share of low-lying ground | ~3,400 DEM samples on a 350 m grid inside wards; "low-lying" = below the city's 25th percentile |
| Water | distance to the Musi, distance to nearest lake, lake cover within 500 m, nala/drain density | OSM `waterway=*`, `natural=water`, `landuse=reservoir`; distances from ward centroid in UTM 44N |
| Land cover | built-up land share, major-road density (km/km²), green share, imperviousness index | OSM residential/commercial/industrial land use and primary–tertiary roads intersected with each ward; imperviousness = rank-normalised built-up share and road density × (1 − green share), so uneven OSM mapping doesn't dominate |
| Climate | 99th-percentile daily rain | ERA5 1991–present at each zone's centre |

## Labels

`datasets/labels/flood_reports.csv` lists 60 reports, each with its URL. A ward is positive for a flood type if any report of that type names it: **44 of 145 wards** have at least one report. Rows where a locality was assigned to a ward by us (e.g. Hyderguda → Himayath Nagar) are marked `needs_verification = yes`; verify these against the GHMC ward map before the final review.

## Flood mechanisms (why there is more than one model)

The first version pooled every report into one label and scored ROC-AUC ≈ 0.53 (a coin flip). Splitting the
reports by event showed why: wards flooded by the **Musi** (2025) are low and on the river bank, while wards
flooded in **2016** are mostly higher, outer wards hit by tank breaches and overflowing nalas. Pooled, these
patterns cancel out. Each report now carries a `mechanism` tag and whether the source *states* the cause or we
*inferred* it:

| Mechanism | Wards | Model |
|---|---|---|
| River (Musi overflow, reservoir release) | 7 | Trained |
| Waterlogging & nala overflow | 31 | Trained |
| Lake / tank breach or overflow | 12 | Trained |
| All pooled | 44 | Trained, kept only as a comparison |

Labels: 60 cited reports (2016–2026) from the RMSI advisory, GHMC's waterlogging-point list (via The News Minute),
HYDRAA, Deccan Herald, Deccan Chronicle, Telangana Today, Gulf News, ETV Bharat, The South First and Siasat.
Adding the GHMC list made the waterlogging model *weaker*, not stronger: waterlogging is driven by junction-level
causes (road works, blocked manholes, drain condition) that ward-average terrain cannot see. The labels were kept
rather than removed to protect the score.

The simulator pairs each mechanism's susceptibility with that mechanism's hazard (drain overload, Musi
release, tank overtopping) and reports the worst one per ward, so the panel can see *why* a ward is at risk.

New feature for tank breaches: **lake area upslope within 3 km** — the area of mapped lakes whose water surface
is above the ward's mean ground level. Lakes below a ward cannot flood it, however close.

## Models and evaluation

Logistic regression (baseline), Random Forest, XGBoost and Gradient Boosting, with class weighting for the 21 % positive rate. With only 145 rows we never report training accuracy:

* **10 × repeated stratified 5-fold CV** — mean ± std of ROC-AUC, PR-AUC, F1, precision, recall, Brier score.
* **Leave-one-zone-out spatial CV** — trains on four zones, tests on the fifth. This is the honest test of whether the model learned physics or just geography.
* **Out-of-fold susceptibility** — the map shows each ward's score from models that never saw its label.
* The deployed model is the tree model with the best mean CV ROC-AUC, so SHAP's TreeExplainer gives exact explanations. Permutation importance is reported alongside SHAP as a cross-check.

## Hazard model

For rainfall *P* (mm/24 h) and curve number *CN* = 98·I + 79·(1 − I) where *I* is imperviousness:

```
S  = 25400/CN − 254           Ia = 0.2 S
Q  = (P − Ia)² / (P − Ia + S)   for P > Ia, else 0
peak runoff = peak-hour intensity × Q/P
overload    = max(0, peak runoff − drain capacity × (1 − blockage)) / capacity
hazard      = 1 − exp(−1.2 · overload · (1 + 0.8·low-lying share + lake proximity))
```

Saturated ground switches CN to antecedent-moisture condition III. A reservoir-release toggle adds hazard to wards within 1 km of the Musi, reproducing the October 2020 and September 2025 mechanism. Urban growth raises built-up share, road density and imperviousness, which flows through **both** the ML model (susceptibility shift) and the runoff calculation.

Lake/tank breach hazard = (1 − e^(−upslope lake ha / 30)) × how far rain exceeds a trigger (150 mm dry, 80 mm when tanks are already full).

**Drain capacity is tied to a source.** The Kirloskar Committee found Hyderabad's drainage grossly inadequate for
more than 12 cm of rain in a day. Drain capacity is calibrated so a ward with median imperviousness starts to overflow
at exactly 120 mm/day; wards that shed more runoff overflow earlier. The peak-hour fraction cancels out of this
comparison, so the result does not hinge on that assumption.

**Minimum-skill rule.** A flood type's ML susceptibility is used in the simulator only if its cross-validated ROC-AUC
is at least 0.65. Below that, the simulator uses the physics hazard with a neutral prior and says so on screen.
With the current data only the river model clears the bar.

## Validation: October 2020 hindcast

`ml/hindcast.py` reruns the twin with the rain each ward actually received on 13 October 2020 (TSDPS weather stations,
inverse-distance interpolated), lakes full and Himayat Sagar gates open, and compares the ward ranking with the wards
named in October 2020 flood reports. Several rankings are compared: the full twin, physics only (uses no labels at all,
so fully independent), the twin with uniform rain, rainfall alone, and ML susceptibility alone.
Report the result as it comes out. At this ward scale the twin does **not** reliably single out the reported wards:
at 150–270 mm almost every ward's drains are overwhelmed, so the ranking mostly follows where the most rain fell
(the east), while many reported floods were in the Old City and Tolichowki, driven by tank breaches and nalas.
The reports themselves are also incomplete. This is a genuine finding about the limits of ward-level modelling,
and the hindcast panel in the app shows it openly.

Assumptions to cite or tune: open-ground CN 79 (soil group C), drain design capacity 20 mm/hr, peak-hour share of daily rain (measured from ERA5 hourly data when available) in `ml/config.py`; tank-overtopping triggers and the Musi rain-only threshold in `ml/hazard.py`; the lake-breach prior (0.4) in `backend/app/services.py`.

## Rainfall statistics

Annual maximum 1-day and 1-hour rainfall from ERA5 are fitted with a Gumbel (EV1) distribution to give 2-, 5-, 10-, 25-, 50- and 100-year return levels, which become simulator presets. When the IMD 1901–2021 file is present, ERA5 annual totals are validated against it (Pearson r and mean bias over overlapping years).

## Limitations (say these before the panel does)

1. **Reporting bias.** Labels come from media and agency reports, which over-cover the Old City and some neighbourhoods. A "false positive" may be real but unreported flooding.
2. **ERA5 is ~25 km reanalysis.** It underestimates local cloudbursts (stations recorded over 200 mm on 13–14 Oct 2020). It's used for climatology and presets, not ward-level differences.
3. **OSM completeness varies.** Rank-normalising built-up share and road density reduces but doesn't remove this.
4. **90 m DEM** cannot see street-level depressions or underpasses.
5. **Drain capacity is a single city-wide assumption.** Ward-level SWD network data would be the most valuable upgrade (Capstone-II).

## Suggested review talk (10 minutes)

1. Why: October 2020 in two sentences, one map. 2. What the twin is: susceptibility vs hazard vs risk. 3. Data: all real, one command, cited labels. 4. Model results: comparison table, spatial CV, SHAP. 5. Live demo: Tolichowki's SHAP, then the October 2020 replay, then add drain blockage. 6. Limitations and Capstone-II extensions.
