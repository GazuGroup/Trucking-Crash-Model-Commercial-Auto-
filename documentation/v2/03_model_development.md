# V2 model development

Development data: features as of 1 January 2025, target = any FMCSA crash in 2025. 1,646,552 eligible carriers, crash rate 2.38%. A carrier-level 80/20 holdout was stratified by fleet band and outcome (1,317,241 train, 329,311 holdout). Tuning used 5-fold cross-validation on the training portion only. The holdout was used once, to compare candidates and to freeze the review rule. The 2026 test and the Canal carriers were not used.

Census fields are the latest MCS-150 filing. Results are exploratory. See [04_validation_report.md](04_validation_report.md).

## What was fit

| Model | Inspected holdout AUC | Within similar fleet sizes |
|---|---|---|
| Fleet size only | 0.643 | 0.527 |
| Logistic regression, full features | 0.719 | 0.677 |
| XGBoost, reduced features only | 0.717 | 0.676 |
| XGBoost, one model per fleet band | 0.731 | 0.691 |
| XGBoost, separate pathways | 0.734 | 0.694 |
| XGBoost, one pooled model | 0.734 | 0.694 |
| Poisson count model (exploratory) | 0.735 | 0.696 |

Up-weighting the rare crash cases (`scale_pos_weight` 5) did not improve cross-validated within-band AUC by the 0.005 margin required to accept distorted probabilities, so the selected settings keep ordinary weights: depth 5, minimum child weight 10, learning rate 0.05, subsample and column sample 0.8.

Separate models per fleet band did not beat one pooled model (within-band AUC 0.691 against 0.694 on inspected holdout carriers). The pooled model is the full pathway.

For carriers with no inspection in the prior 12 months, a reduced model trained only on that group was slightly ahead of the pooled model (within-band AUC 0.776 against 0.775). That model is the reduced pathway. It uses crash history, fleet, operations, and the missing-mileage and missing-driver flags.

The Poisson model, with log(power units) as exposure, ties the pooled model. It was not selected. Power units are the current filing, so the exposure is look-ahead, and the binary model is the one that gets scored.

## What the model uses

Dropping one feature group at a time and refitting, the change in inspected AUC averaged across fleet bands was:

| Dropped group | Change in inspected AUC |
|---|---|
| Operations (mileage, interstate, cargo) | −0.017 |
| Crash history | −0.004 |
| Fleet size and carrier age | −0.004 |
| Violation detail | −0.002 |
| Inspection counts | 0.000 |
| Data-sufficiency flags | 0.000 |
| Safety trends | 0.000 |
| Out-of-service rates | +0.001 |

Mileage and interstate operation move the score more than violation counts. Inspection counts add little once mileage, fleet size, and crash history are present, which matches the small gap between the full model and the reduced model on inspected carriers (0.734 against 0.717).

## Selected holdout result

| Population | AUC | Within similar fleet sizes | Top 10% capture |
|---|---|---|---|
| Inspected | 0.734 | 0.694 | 32% |
| Not inspected | 0.804 | 0.776 | 48% |
| All eligible | 0.859 | 0.819 | 55% |

Within inspected carriers the 0.70 target is met for 4–5 trucks (0.70) and 6–10 trucks (0.71), and missed for 1 truck (0.67) and 2–3 trucks (0.70 on the rounded figure, 0.695 unrounded). The locked 2026 test reproduced this pattern. Details are in the validation report.

Saved artifacts: `models/v2/v2_full.json`, `models/v2/v2_reduced.json`, `models/v2/selection.json`, `models/v2/feature_priors.json`. Seed 42.
