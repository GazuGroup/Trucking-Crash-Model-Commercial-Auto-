# Trucking Crash Risk Model — Version 1

**Status:** Approved for automated underwriting or pricing  
**Document date:** Jan, 2026  
**Model name:** Trucking Crash Risk V1  
**Model type:** XGBoost binary classification (logistic regression baseline)  
**Primary identifier:** USDOT number  
**Outcome definition:** At least one *FMCSA-recorded* crash for a carrier in the subsequent calendar year, conditional on inclusion in the inspection-based cohort.

## 1\. Executive summary

This project uses historical Federal Motor Carrier Safety Administration (FMCSA) safety records to estimate whether a motor carrier will have one or more recorded crashes in the following calendar year. The model supports **investigative screening and risk prioritization** for trucking-insurance product and underwriting teams. It does **not** estimate insurance claim probability, loss costs, claim severity, crash fault, or safety performance per vehicle or mile.

The saved XGBoost V1 model was developed using **2024 inspections, violations, out-of-service measures and crash history** to classify whether a carrier had a recorded crash in **2025**. It was subsequently applied **without retraining** to comparable **2025 features** to predict **2026** recorded-crash occurrence. Evaluation against available 2026 records through **November 23, 2026** yielded ROC-AUC **0.7782**, versus **0.7712** in the original 2025 held-out test. The 2026 evaluation is **provisional** because full-year 2026 outcomes and subsequent reporting revisions are not yet available.

The model uses a **25% predicted-probability threshold** for an experimental **review alert**, not an automatic acceptance, declination, or rating decision. At that threshold, 48,231 of 422,208 evaluated carriers were flagged (11.42%). Of those flagged, 20,340 had a recorded 2026 crash as of the data extract (42.17%). This identified 44.69% of the 45,510 carriers with a recorded 2026 crash in the evaluated cohort.

## 2\. Intended use and key interpretation

**Intended:** Retrieve a USDOT carrier's estimated probability of at least one FMCSA-recorded crash in the target calendar year; prioritize manual investigation; interpret contributing historical safety factors; compare model groups against observed crash occurrence.

**Not intended:** Automatically decline or price coverage; infer that a carrier is unsafe or at fault; estimate crashes per power unit, per mile or per insured vehicle; predict claim frequency, claim severity or premium; make conclusions about all US carriers; claim that a 2026 non-crash label is a confirmed full-year negative.

**Terminology:**

* **Predicted probability** is the model output, e.g. 0.25 = 25% estimated chance of >=1 recorded crash in the following full calendar year under the development target definition. It is not the probability of a crash *on a specific trip*.
* **Risk category** is a fixed probability band (see Section 7); it describes **crash occurrence**, not normalized carrier safety.
* **Review alert** means predicted probability >=25%; it is a workflow flag, not an underwriting judgment.
* **Risk score 0–100** in the original 2025 scoring file is a percentile rank of predicted probabilities among the **396,669 carriers inspected in 2024**, not a second probability and not a nationwide percentile. The 2026 export does not currently provide the same percentile score.

## 3\. Data sources and cohort

|Dataset|Role|Relevant period|Local artifact|
|-|-|-|-|
|FMCSA inspection records|Historical counts, violations, out-of-service features|2024 training / 2025 forecast features|`E:\\TruckingRisk\\data\\processed\\inspections.parquet`|
|FMCSA crash history|Previous-year crash count and 2025 target|2016–2025 archive|`E:\\TruckingRisk\\data\\processed\\crashes\_2016\_2025.parquet`|
|FMCSA crash records|Later-year observed outcomes|2026-01-01 through 2026-11-23 observed in downloaded extract|`E:\\TruckingRisk\\data\\processed\\crashes\_2026\_ytd.parquet`|
|2024→2025 model dataset|Feature engineering and original target|2024→2025|`E:\\TruckingRisk\\data\\processed\\training\_2024\_2025.parquet`|
|2025→2026 feature dataset|Out-of-time input, no model retraining|2025|`E:\\TruckingRisk\\data\\processed\\features\_2025\_for\_2026.parquet`|

**Modeling populations:** 396,669 USDOT carriers with >=1 2024 inspection for the original 2025 target; 422,208 carriers with >=1 2025 inspection for the later 2026 test. This selection does **not** represent all carriers nationally and may be affected by inspection selection, fleet size, and exposure to driving.

**2026 observed extract validation:** 142,055 distinct crash IDs; 116,723 records with valid USDOT numbers; 64,932 distinct USDOT carriers with a crash; dates in the imported data January 1–November 23, 2026. In the 422,208-carrier validation population, 92,945 of those crash records were matched to 45,510 carriers. A total of 25,332 crash records lacked a usable USDOT, and other USDOT-linked crashes fell outside the inspected-2025 scoring cohort. These are not necessarily data errors; they limit outcome linkage and generalizability.

**Data vintage limitation:** Historic records were downloaded or refreshed after some event dates. Reconstructed 2025 features do not guarantee an actual December 31, 2025 information snapshot. A stricter prospective backtest requires an auditable as-of data cutoff and source-update history.

## 4\. Predictive features and transformations

The model uses **10 numeric features**, in the original training order:

|Feature name supplied to XGBoost|Definition|
|-|-|
|`inspections\_2024`|Count of all valid USDOT inspections in the feature year|
|`vehicle\_inspections`|Count of inspections at levels 1, 2, 5 or 6|
|`driver\_inspections`|Count of inspections at levels 1, 2, 3 or 6|
|`vehicle\_violations`|Sum of `vehicle\_viol\_total` across **all inspection levels**|
|`driver\_violations`|Sum of `driver\_viol\_total` across **all inspection levels**|
|`vehicle\_oos\_rate`|Number of eligible vehicle inspections with `vehicle\_oos\_total > 0` / number of eligible vehicle inspections|
|`driver\_oos\_rate`|Number of eligible driver inspections with `driver\_oos\_total > 0` / number of eligible driver inspections|
|`crashes\_2024`|Number of valid-USDOT crash records in the feature year|
|`vehicle\_oos\_missing`|1 if no eligible vehicle inspection; otherwise 0|
|`driver\_oos\_missing`|1 if no eligible driver inspection; otherwise 0|

Rates with zero eligible inspections were set to **0** and separately flagged using the appropriate `\_missing` feature. Missing raw violation totals were treated as 0 during aggregation. Dates and USDOT numbers were parsed/standardized before aggregation. The USDOT number is a **lookup key**, not a predictor.

For 2026 prediction, 2025 aggregates were passed under the saved model's expected feature names: `inspections\_2025` → `inspections\_2024`, and `crashes\_2025` → `crashes\_2024`. This is a **schema compatibility rename**, not reuse of 2024 values.

**Feature reproduction QA:** Rebuilding the 2024 training features from raw inspection and crash data initially yielded 44,001 violation mismatches. All were explained by incorrectly restricting reconstructed violation totals to eligible out-of-service inspection levels. Recalculating violation totals across *all* inspection levels matched the original values for all 43,710 vehicle and 663 driver violations that differed. Carrier IDs, inspection counts, inspection-level counts, OOS rates, and prior-year crashes already matched. This established the correct methodology for the 2025 feature dataset. If a formal 100%-zero-mismatch post-correction assertion is needed, rerun and save the full comparison after correction.

## 5\. Training and internal evaluation

* Binary target: `crash\_target = 1` if a carrier had >=1 USDOT-linked crash record during 2025; otherwise 0 recorded crashes.
* Original retrospective data: 396,669 inspected-2024 carriers, with 50,966 (12.85%) having a recorded 2025 crash.
* Split: stratified 70% training / 15% validation / 15% holdout test, random state 42. Note that this is a *random carrier split*, not an out-of-time train/test split.
* Baseline logistic regression validation ROC-AUC: 0.7526.
* XGBoost configuration: `n\_estimators=400`, `max\_depth=4`, `learning\_rate=0.05`, `subsample=0.8`, `colsample\_bytree=0.8`, `objective='binary:logistic'`, `eval\_metric='logloss'`, `early\_stopping\_rounds=30`, `random\_state=42`, `tree\_method='hist'`; best iteration approximately 223.

|Metric|2025 held-out test|
|-|-:|
|ROC-AUC|**0.7712**|
|Precision at 25% alert threshold|\~0.49|
|Recall at 25% alert threshold|\~0.42|
|F1-score at 25% alert threshold|\~0.46|
|Brier score|**0.0888**|

Initial probability reliability checks on the original test split were encouraging, but they do not constitute production calibration or validated calibration for the 2026 target population. The saved `model\_info\_v1.json` marks the model experimental / not calibrated.

## 6\. 2026 out-of-time validation

The existing JSON model was **loaded unchanged** and applied to 2025 safety aggregates for **422,208 carriers**. Labels came from 2026 crash records available as of the late-November extract; the observed latest crash date was **November 23, 2026**. The model predicts a **full 2026 calendar-year event**; the incomplete observed period and reporting lag make this evaluation provisional.

|Metric|2026 YTD observed-result comparison|
|-|-:|
|ROC-AUC|**0.7782**|
|Average precision (PR-AUC)|0.4475|
|Precision (25% cutoff)|0.4217|
|Recall (25% cutoff)|0.4469|
|F1-score (25% cutoff)|0.4340|
|Accuracy|0.8743|
|Brier score|0.0774|
|Observed crash-carrier prevalence|0.1078|

**Confusion matrix** at predicted probability >=25% (against *currently recorded* crashes): TN 348,807; FP 27,891; FN 25,170; TP 20,340. Here "FP" and "TN" reflect **no crash recorded yet**, not verified absence of a crash over the full year. Because most carriers have no recorded crash, **accuracy is not the principal success measure**; predicting no crash for every carrier would reach approximately 89.22% apparent accuracy in this observed data.

The 2026 ROC-AUC is about **0.0070 higher** than the original 2025 holdout ROC-AUC, supporting useful *ranking discrimination* on later records. It does **not** establish stability of full-year probability calibration, eliminate confounding, or show that the model predicts claims.

## 7\. Risk categories and empirical 2026 outcomes

|Probability band|Display category|2026 carriers|Observed YTD carrier crash rate|Lift vs overall observed 10.78%|
|-|-|-:|-:|-:|
|0–5%|Very Low|107,424|3.35%|0.31×|
|5–10%|Low|165,835|5.51%|0.51×|
|10–25%|Moderate|100,718|12.34%|1.15×|
|25–50%|High|31,091|28.54%|2.65×|
|50–100%|Very High|17,140|66.90%|6.21×|

The model shows monotonic separation: higher predicted categories had higher rates of recorded 2026 YTD crashes. Very High group's observed crash rate was \~20× the Very Low group (66.90% vs 3.35%). This is evidence of **crash-occurrence discrimination** in the inspected-carrier cohort, **not** proof that Very High carriers are more unsafe per vehicle or per mile.

## 8\. Review threshold sensitivity

|Alert threshold|Flagged carriers|Share reviewed|YTD crash rate among flagged|Share of recorded-crash carriers identified|
|-|-:|-:|-:|-:|
|10%|148,949|35.28%|22.00%|72.01%|
|15%|90,143|21.35%|29.97%|59.36%|
|20%|64,171|15.20%|36.32%|51.21%|
|**25%**|**48,231**|**11.42%**|**42.17%**|**44.69%**|
|30%|37,848|8.96%|47.67%|39.64%|
|40%|25,359|6.01%|57.17%|31.86%|
|50%|17,140|4.06%|66.90%|25.20%|

**Provisional recommendation:** Retain **25%** as the demonstration / manual-review flag because it was already established in V1 and offers a manageable 11.42% flagged workload while identifying 44.69% of observed YTD crash-involved carriers. **20%** is a possible alternative where broader screening is more important than review capacity. Do not describe 25% as statistically or economically optimal; underwriting costs, intervention effectiveness, base rates, and fully mature outcomes must determine operational policy. Do not automatically decline carriers based on any threshold.

## 9\. Model explainability

Tree SHAP explains which historical predictors contributed to an individual XGBoost prediction. Its standard waterfall presentation here shows contributions in **log-odds units**, not percentage-point increments, and does not establish causal responsibility.

An example carrier (USDOT 2909719) received an original 2025 retrospective estimated probability **8.13%**, rank score **56.9/100**, Low category, and no review alert. For that carrier, the SHAP waterfall showed that low 2024 inspection activity, zero previous recorded crashes, and zero driver violations reduced its model output relative to the model baseline. The `vehicle\_oos\_missing=1` input means no *eligible* vehicle inspection for the rate calculation; it does **not** mean the carrier passed an inspection.

Explainability does not resolve exposure confounding: more trucks, miles, or inspected activity can increase the chance of *any* recorded crash even if the per-unit risk is low.

## 10\. Deliverables, notebooks and file paths

**Notebooks** (`E:\\TruckingRisk\\notebooks\\`):

1. `01\_data\_exploration.ipynb` — profiling, cohort creation and data exploration.
2. `02\_feature\_engineering.ipynb` — 2024 safety feature/2025 outcome dataset.
3. `03\_logistic\_regression.ipynb` — baseline classification.
4. `04\_xgboost\_model.ipynb` — XGBoost training, holdout evaluation, calibration checks, SHAP exploration.
5. `05\_explainability\_scoring.ipynb` — carrier lookup, risk categories, SHAP explanations, 2025 retrospective scores export.
6. `06\_2026\_out\_of\_time\_validation.ipynb` — 2026 YTD crash ingestion, 2025 feature reproduction, 2026 scoring and later-year validation.

**Model and metadata:**

* `E:\\TruckingRisk\\models\\crash\_risk\_v1.json`
* `E:\\TruckingRisk\\models\\model\_info\_v1.json`

**Scoring and comparison tables:**

* `E:\\TruckingRisk\\data\\processed\\carrier\_risk\_scores\_v1.parquet` — 396,669 original scored carriers, original-period probabilities and relative percentiles.
* `E:\\TruckingRisk\\data\\processed\\features\_2025\_for\_2026.parquet` — 422,208 2025 feature rows.
* `E:\\TruckingRisk\\data\\processed\\crash\_predictions\_2026.parquet` — 422,208 later-year predictions.
* `E:\\TruckingRisk\\data\\processed\\validation\_2026\_ytd.parquet` — matched 2026 predictions and observed outcomes.

Note: A planned underwriter CSV export is not assumed complete unless separately generated and verified. The initial scored files are not automatically current for a new submission date.

## 11\. Demonstration workflow (evaluation only)

A product manager or underwriter can use a read-only Excel/CSV export of a selected set of USDOT carriers, or run the existing notebook's `carrier\_risk(dot\_number)` lookup against a saved scoring table. A simple prototype could display: USDOT; probability and prediction year; category; review flag; available historical feature values; and SHAP explanation. Label all screens **“Experimental FMCSA crash-occurrence model — not for live underwriting or pricing.”** The historical score files do not perform on-demand predictions for arbitrary USDOT records and are limited to their respective inspected-year cohorts.

For a fair 2026 demonstration, use **2026 predictions built from 2025 features** and specify that the target is **any recorded crash in 2026**, not whether a particular crash definitely happened or was caused by the carrier. When no 2026 crash appears in FMCSA records, say **“No linked crash currently recorded in the downloaded 2026 YTD extract.”**

## 12\. Known limitations and risks

1. **Exposure and fleet size:** A binary “at least one crash” target is heavily influenced by operation size and activity. Historical 2024/2025 fleet or mileage exposure is not included. Current (2026) power units are **not acceptable substitutes** for historical 2024/2025 exposures in retrospective predictors.
2. **Inspection-based sampling:** Carriers with no qualifying prior-year inspection are unscored; inspected carriers may differ systematically from the full carrier universe.
3. **Reporting completeness:** FMCSA may revise records; crash records may omit/incorrectly report a USDOT; 2026 outcomes are incomplete through year-end and subject to lag.
4. **Label limitations:** “Zero linked recorded crashes” is not proof of zero real crashes. Reportability conditions, matching issues and late reporting can affect targets.
5. **Data timing:** Source snapshots pulled later may include corrections not available at the forecast date. A genuine historical as-of-date snapshot is needed to rule out operational look-ahead entirely.
6. **Calibration shift:** Observed 2026 YTD incidence (10.78%) is below the original 2025 full-year cohort incidence (\~12.85%); comparing full-year probabilities to YTD outcomes can overstate predicted event rates. Brier scores across these periods are not perfectly like-for-like.
7. **No claims outcomes:** No reported insurance claim, reserve, severity, premium, coverage or fault dataset is used. The model should not be marketed as an insurance claims model.
8. **No causal attribution:** SHAP contributions are model explanations, not evidence that a violation or inspection caused a crash.
9. **Threshold policy:** The 25% alert threshold is provisional and has not been optimized for business costs or governance requirements.
10. **Model governance:** No production controls for fairness, monitoring, drift, recency, scoring-time availability, retraining triggers, access permissions or regulator-specific use requirements have yet been implemented.

## 13\. Recommended next milestones

**Before production:** Obtain mature 2026 annual data and rerun the 2026 evaluation; build time-stamped as-of feature snapshots; formally check 2024 feature reproduction after corrections; test calibration and segmentation over multiple years; evaluate lift and cost/benefit under underwriting capacity constraints; conduct appropriate governance and independent model review.

**Version 2 candidate:** Let insurers upload historical **USDOT + year + power-unit counts** (for example, 2024/2025), and ideally annual miles or earned exposure, to calculate exposure-normalized crash frequency or count-based risk. Keep a clear distinction between the original “any crash in a year” target and any later exposure-adjusted safety model.

**User-facing prototype:** Start with an accessible read-only CSV/Excel demonstration; later create a USDOT lookup UI with verified prediction year, cohort coverage, clear caveats and feature explanations.

## 14\. Model card summary for product stakeholders

**Question answered:** “Given this carrier’s prior-year FMCSA inspection and crash history, does the model estimate a higher or lower probability of at least one *recorded* crash in the following calendar year?”

**What our test showed:** On 422,208 carriers inspected in 2025, the unchanged model achieved **0.7782 ROC-AUC** when predictions for 2026 were compared to available crashes through **November 23, 2026**. The predicted Very High group had **66.90%** observed YTD recorded-crash occurrence, compared with **3.35%** for Very Low. At the experimental 25% review threshold, **11.42%** were flagged and **44.69%** of crash-involved carriers in the observed extract were flagged.

**What cannot be claimed:** Final full-year 2026 accuracy, causal unsafe driving, normalized crash risk per truck or mile, insurer loss/claim outcomes, or production suitability without further validation.

\---

*This document records the exploratory notebook results supplied through November 27, 2026; it is not an independently audited model validation report. Recompute metrics from saved versioned artifacts before external or regulatory use.*

