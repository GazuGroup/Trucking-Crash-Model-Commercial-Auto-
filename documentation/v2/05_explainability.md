# V2 explainability

Scores rank relative crash likelihood from FMCSA records. A score is not a finding that the carrier operated unsafely, not a cause of a crash, and not a probability of an insurance claim. The outcome the model was trained on is an FMCSA-reported crash, which is not the same thing as a claim.

## How a score is produced

`src/v2/scoring.py` builds features as of 1 January of the prediction year and routes the carrier:

| Situation | Result |
|---|---|
| No census record, missing power units or registration date, or registered less than 12 months with no inspection and no crash | `insufficient_data`, no probability |
| Census record present but not an active 1–10 power-unit carrier | `out_of_scope` |
| At least one inspection in the prior 12 months | full model |
| No inspection in the prior 12 months | reduced model (crash history and census fields) |

The probability is the model's own predicted frequency of at least one crash in the prediction year. The percentile is that probability's rank among eligible carriers scored for the same year. Categories are Low (0–50), Moderate (50–75), Elevated (75–90), and High (90–100). `review_flag` is High, the top 10%.

The reasons attached to a score are the three features with the largest positive TreeSHAP contributions. "Raises risk" means the feature pushed this carrier's score up relative to the model's baseline. It does not mean the feature caused a crash.

## What drives scores in 2026

Mean absolute SHAP contribution on a 200,000-carrier sample of each pathway:

**Full model (inspected carriers).** Driver inspections in the last 12 months, reported mileage, power units, interstate operation, days since the last crash, and days since the last inspection. Inspection history as a group outweighs violation detail. Out-of-service rates contribute little, which matches the ablation: dropping them did not reduce AUC.

**Reduced model (no recent inspection).** Reported mileage, interstate operation, years since registration, and power units. Crash history is present and smaller than the census fields. For these carriers the model is mostly separating fleets by size, mileage, and operation type, which is why their overall AUC looks high and why a 1-truck carrier with no inspection is rarely flagged.

## 2026 population

Of 1,773,190 eligible carriers, 1,665,529 were scored (93.9%) and 107,661 returned insufficient data. Scored carriers split into 353,267 full-model and 1,312,262 reduced-model.

| Category | Carriers | Partial-year crash rate | Share of crash carriers |
|---|---|---|---|
| Low | 831,917 | 0.22% | 6% |
| Moderate | 416,396 | 1.1% | 14% |
| Elevated | 249,830 | 3.2% | 25% |
| High | 167,386 | 10.6% | 55% |

The partial year runs through 23 November 2026, so these rates understate a full year. The High rate is still about 50 times the Low rate.

Example rows, one per pathway and category, are in `data/processed/v2/results/09_example_outputs.csv`. The full scored file is `data/processed/v2/scores_2026.parquet`.
