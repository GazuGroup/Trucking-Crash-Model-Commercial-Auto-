# Portal: V1 and V2 models

The underwriting portal (`python run.py`, default `http://127.0.0.1:8080`) supports two scoring modes from the top bar:

- **V1 · inspected cohort** — precomputed 2026 scores for carriers with a 2025 FMCSA inspection; review alert uses the admin probability threshold.
- **V2 · small fleet** — active 1–10 power-unit carriers; live lookup scoring; batch screening joins `data/processed/v2/scores_2026.parquet`. Review alert is the frozen national top 10% (percentile ≥ 90).

The signed cookie `portal_model` remembers the choice (`PORTAL_DEFAULT_MODEL`, default `v2`).

## Environment variables

| Variable | Default |
|----------|---------|
| `PORTAL_DEFAULT_MODEL` | `v2` |
| `PORTAL_PREDICTION_YEAR` | `2026` |
| `PORTAL_V2_DATA_DIR` | `data/processed/v2` |
| `PORTAL_V2_MODEL_DIR` | `models/v2` |
| `PORTAL_DATA_DIR` | `data/processed` (V1 parquets) |
| `PORTAL_MODEL_DIR` | `models` (V1 booster) |

## Data required for V2

- `models/v2/` — `v2_full.json`, `v2_reduced.json`, `decision_rules.json`, `percentile_reference.json`, `feature_priors.json`
- `data/processed/v2/scores_2026.parquet` — regenerate with `python -m src.v2.scoring --population`
- FMCSA processed parquets used by `src/v2/features.py` (same as the V2 training pipeline)

V1 mode still needs V1 prediction and feature parquets plus the driver contribution cache under `instance/cache/`.

## Screening jobs

New jobs record which model was used (`screening_job.model`). Existing jobs default to `v1`. Upgrading an old `portal.db` adds the `model` column automatically on startup.