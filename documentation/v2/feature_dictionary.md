# V2 feature dictionary

Code: [`src/v2/features.py`](../../src/v2/features.py), function `build_features(as_of, target_year, dots, priors)`.

## Conventions

- **As-of date.** Every predictor uses records dated strictly before the as-of date (1 January of the prediction year). Records dated on the as-of date are excluded; `tests/v2/test_features.py` checks this.
- **Inspection and violation window: 12 months.** The public inspection extract (FMCSA dataset `fx4q-ay7w` and its companions) is a rolling three-year window that starts on 2023-11-19. For the development year (as of 2025-01-01) only about 13 months of history exist, so 24- and 36-month inspection windows would mean different things in development and in the test. They are not model features. `insp_24m` is kept as a routing column for scoring.
- **Crash windows: 12, 24 and 36 months.** Crash files cover 2016–2025 completely and 2026 through 23 November.
- **Census fields are look-ahead.** Power units, drivers, mileage, operation type, hazmat flag, cargo and status come from the current MCS-150 snapshot, not the value on the as-of date. `census_after_as_of` (not a model feature) marks carriers whose latest filing is dated on or after the as-of date. That was 36% of the development population, and their 2025 crash rate was 5.1%, against 0.9% for the rest. All V2 results are therefore exploratory, and validation reports a sensitivity check restricted to carriers whose filing predates the as-of date.
- **Missing values.** Counts default to 0 when a carrier has no records. Rates and "days since" values are left missing (NaN) when the denominator or event is absent; XGBoost learns a default direction for missing values, and logistic regression uses median imputation with missing-value indicators.
- **Smoothing.** Rates marked "smoothed" are shrunk toward the fleet-band rate: (events + k × band rate) / (inspections + k), with k = 3. Band rates come from the development year and are reused for later years (`models/v2/feature_priors.json`), so smoothed values stay on the same scale.

## Population and identifiers (not model features)

| Column | Source | Logic |
|---|---|---|
| `dot_id` | census | USDOT number |
| `eligible` | census | status `A`, power units 1–10, `add_date` before the as-of date |
| `fleet_band` | census | 1, 2-3, 4-5, 6-10 (11+ or unknown outside scope) |
| `has_census` | census | False for USDOT numbers missing from the census |
| `census_after_as_of` | census | `mcs150_date` on or after the as-of date (look-ahead marker) |
| `insp_24m`, `no_insp_24m` | inspections | 24-month inspection count; routing only (the "older inspections only" sufficiency label) |
| `insp_band` | inspections | 0, 1-2, 3-5, 6+ inspections in 12 months; reporting segment |
| `crash_target` | crash file of the target year | 1 if any FMCSA-reported crash in the target calendar year (2026: through 23 Nov) |
| `crash_count_target` | same | number of crashes in the target year; Poisson challenger label |

## A. Inspection history (window: 12 months)

| Feature | Logic | Missing |
|---|---|---|
| `insp_12m` | inspections | 0 |
| `veh_insp_12m` | inspections at levels 1, 2, 5, 6 (vehicle examined) | 0 |
| `drv_insp_12m` | inspections at levels 1, 2, 3, 6 (driver examined) | 0 |
| `insp_with_viol_12m` | inspections with at least one violation | 0 |
| `pct_insp_with_viol` | `insp_with_viol_12m / insp_12m` | NaN if no inspections |
| `days_since_insp` | days from last inspection to the as-of date | NaN if none |
| `insp_per_pu` | `insp_12m / power_units` | NaN if no power units |

## B. Out-of-service (window: 12 months)

| Feature | Logic | Missing |
|---|---|---|
| `veh_oos_insp_12m` | vehicle inspections with a vehicle OOS order | 0 |
| `drv_oos_insp_12m` | driver inspections with a driver OOS order | 0 |
| `veh_oos_rate_s` | smoothed `veh_oos_insp_12m / veh_insp_12m` | NaN if no vehicle inspections |
| `drv_oos_rate_s` | smoothed `drv_oos_insp_12m / drv_insp_12m` | NaN if no driver inspections |
| `any_oos_rate_s` | smoothed inspections with any OOS / inspections | NaN if no inspections |
| `oos_viol_12m` | violations flagged out-of-service (violation file) | 0 |
| `repeat_oos_insp` | 1 if two or more inspections had an OOS order | 0 |

## C. Violation detail (window: 12 months)

Totals come from the inspection file. Category, severity and repeat features come from the violation-level file (`876r-jsdb`, joined on `inspection_id`). Categories follow [`violation_category_map.csv`](violation_category_map.csv): about 80% of violations match an SMS violation code (giving the BASIC category and severity weight); the rest use regulation-part and description rules.

| Feature | Logic | Missing |
|---|---|---|
| `veh_viol_12m`, `drv_viol_12m` | vehicle / driver violations | 0 |
| `veh_viol_per_insp_s`, `drv_viol_per_insp_s` | smoothed violations per vehicle / driver inspection | NaN if no inspections of that kind |
| `severity_12m` | sum of SMS severity weights | 0 |
| `severity_per_insp` | `severity_12m / insp_12m` | NaN if no inspections |
| `unsafe_viol_12m` | unsafe-driving violations | 0 |
| `speeding_viol_12m` | speeding violations (a subset of unsafe driving) | 0 |
| `hos_viol_12m` | hours-of-service violations | 0 |
| `drug_alc_viol_12m` | drug and alcohol violations | 0 |
| `driver_fitness_viol_12m` | driver-fitness violations | 0 |
| `brake_viol_12m`, `tire_viol_12m` | brake / tire violations | 0 |
| `hazmat_viol_12m` | hazmat violations | 0 |
| `distinct_viol_codes_12m` | distinct normalized violation codes | 0 |
| `repeat_viol_types_12m` | violation codes cited in two or more separate inspections | 0 |
| `days_since_viol` | days since the last inspection with a violation | NaN if none |

## D. Crash history (windows: 12, 24, 36 months)

| Feature | Logic | Missing |
|---|---|---|
| `crashes_12m`, `crashes_24m`, `crashes_36m` | FMCSA-reported crashes | 0 |
| `fatal_crashes_36m`, `injury_crashes_36m`, `tow_crashes_36m` | crashes with fatalities / injuries / tow-away | 0 |
| `days_since_crash` | days since the last crash | NaN if none in 36 months |
| `repeat_crash_36m` | 1 if two or more crashes in 36 months | 0 |

## E. Fleet (census, current filing)

| Feature | Logic | Missing |
|---|---|---|
| `power_units` | MCS-150 power units | eligibility requires 1–10 |
| `drivers` | MCS-150 total drivers | NaN if blank |
| `driver_ratio` | `drivers / power_units` | NaN if drivers missing |
| `carrier_age_years` | years from `add_date` to the as-of date | `add_date` is required for eligibility |

## F. Operations (census, current filing)

| Feature | Logic | Missing |
|---|---|---|
| `mileage` | MCS-150 annual mileage (0 treated as missing) | NaN |
| `mileage_per_pu` | `mileage / power_units` | NaN if mileage missing |
| `interstate` | `carrier_operation = 'A'` (interstate) | 0 |
| `hazmat_carrier` | `hm_ind = 'Y'` | 0 |
| hauling flags (16) | V1 `carrier_hauling_flags` view: auto/boat, container, courier, driveaway, dry bulk/hopper/farm, dry van, dump/coal, flatbed, long haul, mobile home, refrigerated, service truck, tanker/fuel, taxi, van, waste | 0 |

## G. Safety trends

| Feature | Logic | Missing |
|---|---|---|
| `insp_trend_h2_h1` | inspections in the last 6 months minus the prior 6 | 0 |
| `oos_trend_h2_h1` | OOS rate, last 6 months minus prior 6 | NaN unless inspected in both halves |
| `viol_trend_h2_h1` | violations per inspection, last 6 months minus prior 6 | NaN unless inspected in both halves |
| `crash_trend` | crashes in the last 12 months minus the prior 12 | 0 |

Year-over-year inspection trends are not trainable: there is only one inspection year before the 2025 target.

## Data-sufficiency flags (model features)

| Feature | Logic |
|---|---|
| `no_insp_12m` | no inspection in 12 months |
| `limited_history` | 1–2 inspections in 12 months |
| `missing_mileage`, `missing_drivers` | census field blank or zero |
| `no_veh_insp_12m`, `no_drv_insp_12m` | no vehicle / driver inspection in 12 months |

## Feature sets

- **Full** (`FULL_FEATURES`): every feature in groups A–G plus the sufficiency flags. Used for carriers inspected in the prior 12 months.
- **Reduced** (`REDUCED_FEATURES`): crash history, fleet, operations, `missing_mileage`, `missing_drivers`, `crash_trend`. Used for carriers with no inspection in 12 months. These features also exist for earlier years, so the reduced model is validated chronologically (2024 outcomes to 2025 outcomes).
