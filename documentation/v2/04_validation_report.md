# V2 validation report

Locked test scored once on 2026-12-13, after the model and the review rule were frozen. Outcomes are FMCSA-reported crashes from 1 January through 23 November 2026, so this test is provisional and partial-year. Predicted probabilities are on a full-year scale, which is why 2026 observed rates run below the predictions (about 77% to 87% of the predicted rate by fleet band). Ranking, not the probability level, is what this test measures.

Census fields are the latest MCS-150 filing, not the filing as of 1 January 2026. Every result is exploratory. Restricting to carriers whose filing predates 1 January 2026 leaves the inspected AUC at 0.719, against 0.732 on all inspected carriers.

## Coverage

Eligible population: 1,773,190 active carriers with 1–10 power units registered before 2026. Of these, 33,955 had at least one FMCSA crash in the partial year (1.91%).

| Model | Carriers scored | Coverage | Share of crash carriers covered |
|---|---|---|---|
| V1 | 353,267 | 19.9% | 66.3% |
| V2 | 1,773,190 | 100% | 100% |

V1 only scores carriers with a 2025 inspection. V2 scores every eligible carrier: the full model when there was an inspection in the prior 12 months (353,267), and the reduced model otherwise (1,419,923).

## Did it rank crashes?

| Population | Carriers | Crash rate | AUC | Within similar fleet sizes |
|---|---|---|---|---|
| Inspected in the prior 12 months | 353,267 | 6.4% | 0.732 | 0.683 |
| Not inspected | 1,419,923 | 0.81% | 0.798 | 0.768 |
| All eligible | 1,773,190 | 1.91% | 0.852 | 0.808 |

The 0.85 figure is mostly fleet size and whether the carrier was inspected. The requirement is an AUC of 0.70 or higher within each fleet band, judged on carriers the model can actually tell apart.

Inspected carriers, 2026, by fleet size:

| Fleet band | AUC | Top-decile capture of that band's crash carriers |
|---|---|---|
| 1 | 0.638 | — |
| 2–3 | 0.677 | — |
| 4–5 | 0.697 | — |
| 6–10 | 0.712 | — |
| 1–2 inspections | 0.682 | 28% |
| 3–5 inspections | 0.688 | 26% |
| 6 or more inspections | 0.697 | 23% |

The 0.70 target is met for 6–10 power units and missed for 1 truck. The 2–3 and 4–5 bands are just under it. On the development holdout the same inspected within-band AUC was 0.694, so the test did not reveal a drop.

The top 10% of all eligible carriers contains 54% of the 2026 crash carriers (5.4 times a random sample). Decile 10 had a 10.3% observed crash rate against a predicted 12.6%. Decile 1 had 0.08%.

## V1 on the same carriers, same review volume

Comparison is only on the 353,267 carriers both models score. V1 was trained on 2024–2025, so it is not compared on the development year.

| | V1 | V2 |
|---|---|---|
| AUC | 0.676 | 0.732 |
| Within similar fleet sizes | 0.640 | 0.683 |
| Top 10% of this population: crash carriers found | 6,184 (27.5%) | 7,379 (32.8%) |
| Top 10% precision | 17.5% | 20.9% |
| Top 25%: crash carriers found | 11,081 (49.2%) | 12,819 (57.0%) |

V2 is ahead in every fleet band and at every review share from 5% to 25%. The gain is largest where history is thin: carriers with 1–2 inspections score 0.682 under V2 and 0.592 under V1.

## Review rule

Frozen on the development holdout, before 2026 was scored: review the top 10% of the eligible population (percentile at or above 90). Applying the development probability cutoff instead of the 2026 percentile flags 9.7% of 2026 carriers and finds 53% of crash carriers, against 10% and 54% for the percentile rule. The volume does not drift.

A single 10% cutoff across all fleet sizes mostly selects larger fleets, because they crash more often:

| Fleet band | Share flagged | Recall of that band's crash carriers |
|---|---|---|
| 1 | 2.8% | 18% |
| 2–3 | 13% | 51% |
| 4–5 | 30% | 75% |
| 6–10 | 48% | 86% |

A fixed probability of 0.25, which is V1's alert, flags 0.8% of eligible carriers and finds 11% of crash carriers. It is not the V2 rule.

## Use

V2 is a better ranker than V1 on the carriers V1 can score, and it scores the 80% of small fleets V1 skips. It does not meet the 0.70 within-band target for 1-truck carriers, and a single top-10% review list under-reviews 1-truck fleets. Use it to order a review queue, with a separate share of reviews reserved for 1-truck and 2–3 truck fleets if those fleets are the book. Do not treat a score as a finding of unsafe operation, a crash cause, or a claim probability. The 2026 result is provisional until a full year of crashes is available.
