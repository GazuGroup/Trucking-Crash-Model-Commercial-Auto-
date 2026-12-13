# V2 Phase 1: small-fleet exploration

This uses the current MCS-150 power-unit count to mark carriers as 1, 2–3, 4–5, or 6–10 trucks. That count is the latest filing, not the fleet size at the start of 2024 or 2025. Treat every cut below as exploratory. Inactive carriers are reported separately so they do not hide the rates among carriers that are still authorized.

Source tables: `data/processed/v2/audit/`. Chart: `documentation/v2/figures/crash_rate_by_fleet_band.svg`.

## How many small fleets there are

| Current fleet size | All statuses | Active now | Active and inspected in 2025 | Active 2025 crash rate |
|---|---:|---:|---:|---:|
| 1 truck | 2,486,465 | 1,183,424 | 152,082 | 1.08% |
| 2–3 | 861,765 | 484,273 | 106,387 | 2.36% |
| 4–5 | 237,822 | 139,179 | 47,508 | 5.00% |
| 6–10 | 178,029 | 104,222 | 47,364 | 8.80% |
| **1–10** | **3,764,081** | **1,911,098** | **353,341** | **2.11%** |

The 2025 crash rate is the share of carriers with at least one USDOT-linked crash that year. It rises almost in a straight line with fleet size. A model that sees power units, or anything that stands in for power units, will look accurate on a mixed population of 1-truck and 10-truck carriers even when it cannot tell two 1-truck carriers apart.

2026 year-to-date rates are lower in every band (about 0.50%, 1.26%, 2.72%, and 4.84% across all statuses). That drop is the incomplete year, not a sudden improvement in safety. The 2026 test stays provisional.

## Most small fleets have no recent inspection

V1 scores a carrier only when that carrier had at least one inspection in the prior year. Every small fleet with a 2025 inspection is currently active, and V1 scored all 353,341 of them. That is **18.5% of active small fleets** and **9.4% of all small fleets**. The remaining active carriers had no 2025 inspection:

| Fleet size | Active carriers with no 2025 inspection |
|---|---:|
| 1 truck | 87.1% |
| 2–3 | 78.0% |
| 4–5 | 65.9% |
| 6–10 | 54.6% |
| 1–10 | 81.5% |

A 90% scoring-coverage target means scoring the group with no recent inspection, not tuning the existing inspected-carrier model. Those carriers are a different population. Among active small fleets with no 2025 inspection, the 2025 crash rate is about **0.70%** (10,919 of 1,557,757). Among those with at least one 2025 inspection, it is about **8.3%** (29,460 of 353,341). Missing inspections are not evidence of safe operation, and they are also not evidence of high risk. The base rate is simply much lower.

Carriers with no inspection still account for those 10,919 recorded crashes. Leaving them unscored, which is what V1 does, misses about 27% of the 2025 crashes in the active small-fleet population (10,919 of 40,379).

The local inspection file cannot measure "inspected in the last three years." It starts on 19 November 2023. Across all statuses, 473,062 small fleets (12.6%) had an inspection in 2024 or 2025.

## Crash rate also rises with inspection count

2025 crash rate by current fleet size and 2025 inspection count, all statuses:

| Fleet size | 0 inspections | 1–2 | 3–5 | 6 or more |
|---|---:|---:|---:|---:|
| 1 truck | 0.34% | 4.1% | 6.6% | 16.0% |
| 2–3 | 0.63% | 5.5% | 10.2% | 15.9% |
| 4–5 | 1.11% | 7.3% | 13.5% | 20.6% |
| 6–10 | 1.50% | 9.8% | 16.4% | 26.4% |

Inspection volume and fleet size both track the chance of at least one recorded crash. That is exposure, not by itself a safety finding. Within a single fleet-size row, more inspections still mean a higher crash rate, so an inspection count will keep predicting "any crash" even after fleet size is held roughly constant.

## Cargo and carrier age

Cargo flags are multi-label, so a carrier can sit in more than one row. These are active small fleets, and the flag is the current filing. The project's hauling views should replace this proxy in Phase 2.

| Current cargo flag | Active small fleets | 2025 crash rate |
|---|---:|---:|
| General freight | 1,003,965 | 2.9% |
| Building materials | 595,982 | 2.3% |
| Grain and feed | 216,695 | 2.8% |
| Motor vehicles | 188,454 | 2.5% |
| Metal and sheet | 153,766 | 3.8% |
| Hazmat indicator | 128,592 | 2.9% |
| Produce | 127,935 | 5.1% |
| Dry bulk | 125,059 | 4.4% |
| Household goods | 115,367 | 2.9% |
| Refrigerated food | 114,418 | 5.6% |
| Meat | 114,418 | 5.6% |
| Livestock | 75,053 | 2.5% |
| Passengers | 55,386 | 1.1% |

Refrigerated food and meat are the same set of carriers in this slice. Produce, dry bulk, and refrigerated freight sit above general freight. Passenger carriers sit below. The gaps are real enough to test as features, and too tangled with fleet size to treat as a finished result.

Carrier age, from the registration date to 1 January 2025, among active small fleets: 0–1 years 1.8%, 2–4 years 3.3%, 5–9 years 3.0%, 10 years or more 1.8%. Age is a weak signal next to fleet size. 137,908 registration dates did not parse, and that bucket has almost no 2025 crashes, so it should not be read as an age effect.

## V1 inside the small-fleet population

Evaluated on the 353,341 small fleets V1 could score, against 2026 crashes recorded through 23 November. This is the same provisional label used in the national V1 test. National V1 ROC-AUC on 422,208 carriers was 0.778. On this small-fleet slice it is **0.676**.

| Segment | Carriers | 2026 YTD crash rate | V1 ROC-AUC | Inspections-only AUC | Prior-crashes-only AUC | Power-units-only AUC | Share flagged at 25% | Share of crash carriers flagged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All scored small fleets | 353,341 | 6.4% | 0.676 | 0.653 | 0.558 | 0.661 | 5.3% | 17.2% |
| 1 truck | 152,082 | 3.4% | 0.600 | 0.581 | 0.526 | 0.500 | 1.5% | 5.9% |
| 2–3 | 106,387 | 5.9% | 0.630 | 0.609 | 0.537 | 0.540 | 3.8% | 9.2% |
| 4–5 | 47,508 | 9.4% | 0.652 | 0.623 | 0.554 | 0.529 | 8.9% | 18.8% |
| 6–10 | 47,364 | 14.1% | 0.672 | 0.642 | 0.572 | 0.541 | 17.0% | 32.2% |
| 1–2 inspections | 231,631 | 4.2% | 0.592 | 0.551 | 0.532 | 0.611 | 0.2% | 0.9% |
| 3–5 inspections | 78,011 | 7.9% | 0.603 | 0.539 | 0.544 | 0.637 | 2.4% | 5.9% |
| 6 or more inspections | 43,699 | 14.9% | 0.628 | 0.570 | 0.566 | 0.631 | 37.1% | 52.2% |

Reading the table:

- Fleet size alone (AUC 0.661) is almost as strong as the full V1 model (0.676) when 1-truck and 10-truck carriers are pooled. Most of V1's apparent skill in this population is size.
- Inside one size band, power units add little, and V1's AUC falls to 0.60 for 1-truck carriers and 0.63 for 2–3 truck carriers. There is some remaining signal. It is modest.
- Inside the 1–2 and 3–5 inspection bands, power units still outrank V1. The model is not separating sparse-history carriers of similar size. It is still leaning on size and activity.
- At the 25% flag, V1 marks 5.3% of scored small fleets and catches 17% of their recorded 2026 crashes. For 1-truck carriers it catches 6%. The national figure was 45% of crash carriers, because the national cohort contains the large fleets where the flag works.
- V1's average predicted probability on this slice is 9.6%, against a 6.4% year-to-date crash rate. The scores sit high relative to these outcomes. Part of that is the incomplete 2026 year. Part is that small fleets crash less often than the inspected national cohort the model was built on.

By decile of V1 score, the observed 2026 crash rate moves from 3.0% in the bottom decile to 17.5% in the top decile, a lift of 2.7 times the 6.4% base rate. The bottom seven deciles are packed between 3.0% and 6.2%. The model does not spread small fleets across a wide risk range. It isolates a somewhat worse top tenth.

## What this means for the success criteria

| Target | What the current data says |
|---|---|
| Beat V1 and a fleet-size baseline inside small fleets | The bar is low. V1 is only 0.015 AUC above fleet size on the pooled scored population, and it loses to fleet size in the sparse-inspection bands. A model can beat V1 without being useful. The test that matters is AUC inside each size band, especially 1 truck and 2–3 trucks. |
| ROC-AUC of 0.70 | Not supported by anything V1 achieves inside a size band (0.60–0.67). Possible on a pooled population because size alone is already 0.66. A pooled 0.70 that disappears inside a band should be reported as a failure of the differentiation target. |
| Score 90% of carriers | Requires a path for carriers with no recent inspection. That path must publish its own AUC. Their crash rate is about 0.7%, so a high AUC there can still be a weak underwriting tool. |
| Do not treat missing inspections as safe | Confirmed. The no-inspection group has a low rate, not a zero rate, and it contains 10,919 of the 2025 small-fleet crashes. |

## Decisions needed before Phase 2

1. **Windows.** Accept the adapted design (2024 features to a 2025 target, then a locked 2026 year-to-date test), or download inspection and SMS history from 2021 through 2023 so the specified three-year windows can be built. Crash history does not need a download.
2. **Population.** Build on active carriers with a current power-unit count of 1–10, and keep the exploratory label, unless a historical fleet-size source is added.
3. **Coverage versus skill.** Agree that the 90% coverage path is a separate reduced-feature score with its own metrics, not a silent extension of the inspected-carrier model.
