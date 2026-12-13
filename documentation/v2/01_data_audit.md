# V2 Phase 1: data audit

Read-only review of the FMCSA files already in this project. No V1 file, prediction, or model artifact was changed. Git is not installed on this machine, so there is no V2 branch. New work is confined to `notebooks/v2_small_fleet/`, `documentation/v2/`, `src/v2/`, `tests/v2/`, `models/v2/`, and `data/processed/v2/`.

The reproducible checks are `notebooks/v2_small_fleet/01_data_audit.py` and `notebooks/v2_small_fleet/_audit_followup.py`. Summary tables are in `data/processed/v2/audit/`.

## What is on disk

| Dataset | Rows | Distinct USDOT | Date range that is actually usable | Notes |
|---|---:|---:|---|---|
| Census (`census.parquet`) | 4,533,061 | 4,533,061 | One current snapshot. Registration dates run from 1974-06-01 to 2026-11-18. Latest filing dates run from 1996 to 2026-11-18. | One row per USDOT. Not a history of fleet size. |
| Inspections | 8,286,107 | 658,704 | 2023-11-19 through 2026-11-17 | `inspection_id` is unique. |
| Crashes, 2016–2025 | 1,869,246 | 406,325 | Full calendar years 2016 through 2025 | `crash_id` is unique. |
| Crashes, 2026 year to date | 142,055 | 64,932 | 2026-01-01 through 2026-11-23 | Provisional. Same limit already documented for V1. |
| SMS violations | 6,664,936 | 468,236 | 2024-10-30 through 2026-10-29 | 1,930 violation codes and 6 BASIC categories. |

Inspection counts by year: 2023 has 257,495 inspections (19 November through 31 December only), 2024 has 2,597,047 across 396,669 carriers, 2025 has 2,842,701 across 422,208 carriers, and 2026 has 2,588,864 through 17 November.

Crash severity fields are populated. Fatal-crash counts, injury-crash counts, and a tow-away flag (`Y` / `N`) exist for every year from 2016. Most recordable crashes are tow-aways, which matches how FMCSA defines a recordable crash.

## There is no historical census

`power_units`, `total_drivers`, `mcs150_mileage`, cargo flags, hazmat, and carrier operation are the values on the latest MCS-150 filing. `mcs150_date` is the date of that filing, not a snapshot vintage. `add_date` is the original registration date and can support carrier age. 605,377 census rows have a blank filing date.

Of 4.53 million carriers, 3,764,081 currently report 1–10 power units, 170,540 report 11 or more, 598,390 report zero, and 50 have a blank power-unit field. Power units parsed cleanly. About 177,667 mileage values and 413,785 driver counts are blank across the whole census.

Status codes are `A` active (2,248,384), `I` inactive (2,283,248), and `P` (1,429).

Using today's fleet size to decide who belonged in a 2024 or 2025 small-fleet population looks backward. The exploration in the companion report is labeled exploratory for that reason. It is not a leakage-free historical backtest. V1's own documentation already says current power units are not an acceptable substitute for historical exposure.

## The specified three-year windows do not fit this extract

| Requested stage | Requested feature years | What the local files can support |
|---|---|---|
| Training, target 2024 | Inspections and violations for 2021–2023 | Inspections do not start until 19 November 2023. SMS violations do not start until 30 October 2024. Crash history back to 2016 is available. |
| Validation, target 2025 | 2022–2024 | 2024 is the first full inspection year. Violation categories cover only November–December 2024. |
| Out-of-time test, target 2026 | 2023–2025 | 2025 inspections are a full year. 2026 crashes stop at 23 November and must stay provisional. SMS categories exist for most of 2025. |

A 36-month inspection or violation history cannot be built. A 24-month inspection history can be built only for a target of 2026, and the first two months of that window (November–December 2023) are a stub. Crash counts over 12, 24, and 36 months are feasible for every target year from 2019 onward.

## SMS violations are not duplicated

`unique_id` repeats because it identifies the inspection, not the violation. A single inspection can carry several violation codes. The combination of that id, USDOT, date, and violation code is unique across all 6,664,936 rows.

One BASIC label is dirty: `Controlled Substances/&#8203;Alcohol` contains an HTML character code. The other five categories are Vehicle Maintenance (4,973,133), Unsafe Driving (644,737), Hours-of-Service Compliance (597,342), Driver Fitness (394,356), and Hazardous Materials Compliance (41,336). Severity weight is populated on every row. That is enough to map speeding, hours-of-service, brakes, tires, and drug-and-alcohol codes, but only inside October 2024–October 2026.

## Other inconsistencies

- The numbered V1 notebooks `01` through `06` in `notebooks/` are empty files. V1's method is recorded in `docs/model_documentation_v1.md`, the saved model, and the processed parquet files. Feature reproduction against those files was checked during the Canal run.
- V1's original 2025 evaluation used a random carrier split, not an out-of-time split. The 2026 test is the out-of-time check, and it is year-to-date.
- Among active carriers with 1–10 power units, `crgo_meat` and `crgo_coldfood` are the same flag on every row (114,418 carriers marked, zero marked on only one of the two). They must not be treated as two independent features until the raw census extract is checked.
- Hauling categories already exist as DuckDB views in `database/trucking_risk.duckdb` (`carrier_hauling_flags`, `carrier_hauling_matches`, `hauling_class_catalog`). Phase 2 should reuse those views rather than invent a second classification. The raw `crgo_*` columns are multi-label and include proxy matches.

## What Phase 2 can use without a new download

- Full-year inspection totals, vehicle and driver inspections, violation totals, and out-of-service counts for 2024 and 2025.
- Crash counts and fatal, injury, and tow-away counts from 2016 through 2025, plus a provisional 2026 label that must not be used for tuning.
- Current census attributes, used only with an explicit "current filing, not historical exposure" label: power units, drivers, mileage, cargo, hazmat, interstate operation, and carrier age from `add_date`.
- Violation-category features only where the SMS file overlaps the feature window. They cannot be a three-year training feature.

## What a new download would unlock

Pre-2024 inspection history, and SMS violation history before October 2024, are the only gaps that block the windows in the requirements. Crash history does not need a download. Census history is not in the current file. FMCSA does not publish a simple official time series of past MCS-150 fleet sizes in this extract. If that history cannot be obtained, fleet-size segmentation stays exploratory.

Recommended adapted design if no download is approved:

| Stage | Features | Target | Role |
|---|---|---|---|
| Development | 2024 inspections, crashes from 2022–2024, current census flagged as exploratory | Full-year 2025 crash | Train and compare models. Carrier holdout only, because there is no earlier inspection year to validate on. |
| Locked test | 2025 inspections, crashes from 2023–2025 | 2026 crashes through 23 November | Score once. Do not use the result to choose features or thresholds. |

That design cannot claim a three-year safety history. It can test whether rates, prior crashes, and data-sufficiency flags improve on V1 inside the small-fleet population.
