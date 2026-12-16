# Trucking Crash Risk V2, small-fleet model

V2 scores carriers with 1–10 power units for the chance of at least one FMCSA-reported crash in the prediction year. V1 is unchanged: `app/`, `models/crash_risk_v1.json`, and the V1 parquet files were not modified. Version string: `v2.0-small-fleet`.

## What the 2026 test showed

Scored once, after the model and the review rule were frozen. Outcomes run through 23 November 2026 and are provisional.

- V2 scores 93.9% of 1,773,190 eligible carriers. Another 6.1% return insufficient data (registered less than a year, with no inspection and no crash). V1 scores 19.9%.
- On the carriers both models score, V2 AUC is 0.73 against V1's 0.68. At a 10% review, V2 finds 33% of crash carriers and V1 finds 27%.
- The 0.70 within-band target is met for inspected fleets of 6–10 trucks and missed for 1 truck (AUC 0.64).
- A single top-10% list mostly selects larger fleets. Reserve part of the review capacity for 1-truck and 2–3 truck fleets if those are the book.
- The Canal 43-carrier file does not separate losses from non-losses (AUC about 0.50). It was not used to train or to set the threshold. With 43 carriers that result is too noisy to move a threshold.

Full write-ups: [03_model_development.md](03_model_development.md), [04_validation_report.md](04_validation_report.md), [05_explainability.md](05_explainability.md), [feature_dictionary.md](feature_dictionary.md).

## How to reproduce

From the repository root, with the FMCSA extracts in `data/processed/` (not in git; rebuild with `python -m src.v2.download_fmcsa`):

```
.venv\Scripts\python -u notebooks\v2_small_fleet\04_historical_feature_build.py
.venv\Scripts\python -u notebooks\v2_small_fleet\05_baseline_models.py
.venv\Scripts\python -u notebooks\v2_small_fleet\06_xgboost_training.py
.venv\Scripts\python -u notebooks\v2_small_fleet\07_out_of_time_validation.py
.venv\Scripts\python -u notebooks\v2_small_fleet\08_calibration_thresholds.py
.venv\Scripts\python -u notebooks\v2_small_fleet\09_explainability_scoring.py
```

Notebooks 07 and 09 read the frozen models. Re-running 06 replaces them; do not re-run 07 against a different model and treat it as the same locked test. `models/v2/decision_rules.json` records the model hashes from the freeze.

Tests: `.venv\Scripts\python -m pytest tests\v2`.

## How to score

```
.venv\Scripts\python -m src.v2.scoring --dot 123456
.venv\Scripts\python -m src.v2.scoring --file carriers.csv --out scores.csv
.venv\Scripts\python -m src.v2.scoring --population --year 2026
```

Output columns: `usdot_number`, `model_version`, `prediction_year`, `fleet_size`, `fleet_size_band`, `crash_probability`, `risk_percentile`, `risk_category`, `review_flag`, `data_sufficiency`, `scoring_status`, `scoring_method`, `top_risk_factors`, `last_data_update`, `scoring_date`.

Percentiles for a single carrier or a file are read from `models/v2/percentile_reference.json`, which was built from the scored 2026 population. `--population` recomputes percentiles within the run.

## Limits

- Fleet size, mileage, drivers, cargo, and status are the current MCS-150 filing, not the values on the as-of date. Back-tested results are exploratory.
- Public inspection history starts on 19 November 2023. Inspection features use 12 months only. A true three-year backtest needs historical MCMIS records from FMCSA.
- The 2026 test is partial-year. Predicted probabilities are full-year frequencies, so they sit above the observed 2026 rates. Use the percentile and the review flag, not a fixed probability carried over from V1.
- Outcomes are FMCSA crashes, not claims. The Canal comparison is local only (`validation/canal_2026/v2_comparison.xlsx`) and is not in the public repository.
- No portal or dashboard changes. The V1 app is untouched.

## Recommended next steps

1. Ask FMCSA for historical MCMIS inspection and census snapshots so fleet size and inspections can be measured as of each as-of date.
2. When 2026 crashes are complete, rescore that year once with the same frozen model. Do not refit first.
3. If reviews must cover 1-truck fleets, set the review share inside each fleet band rather than on the pooled list.
