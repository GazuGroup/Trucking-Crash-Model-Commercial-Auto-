# %% [markdown]
# # V2 Phase 3b: XGBoost, pathways, Poisson challenger, ablations
#
# Same development split as notebook 05. Tuning uses stratified 5-fold CV on the training portion
# (one row per carrier, so folds are carrier-grouped). Model selection and later thresholds use the
# 20% development holdout. The 2026 test and the Canal carriers are not used here.
#
# Comparisons:
# 1. Pooled XGBoost (fleet band as a feature via power units) versus one model per fleet band.
# 2. Unified model (one model, missing-data flags) versus separate pathways (full model trained on
#    inspected carriers, reduced model trained on carriers without inspections).
# 3. Reduced-feature model, also validated chronologically (fit on 2024 target, test on 2025).
# 4. Poisson crash-count model with log(power units) as exposure.
# 5. Feature-group ablation, change in AUC within each fleet band.
# 6. Census look-ahead sensitivity.

# %%
import json
import os
import sys
import time
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.v2.config import MODEL_VERSION, SEED, V2_DATA  # noqa: E402
from src.v2.features import FEATURE_GROUPS, FULL_FEATURES, REDUCED_FEATURES  # noqa: E402
from src.v2.metrics import auc, headline, within_band_auc  # noqa: E402
from src.v2.train import (BANDS, cv_auc, fit_poisson, fit_xgb, predict_poisson, predict_xgb,  # noqa: E402
                          save_booster, save_selection, split_dev)

RESULTS = V2_DATA / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

dev = pd.read_parquet(V2_DATA / "dev_2025.parquet")
train, hold = split_dev(dev)
assert set(hold["dot_id"]) == set(pd.read_parquet(V2_DATA / "dev_holdout_ids.parquet")["dot_id"])
insp_tr, insp_ho = train["insp_12m"] > 0, hold["insp_12m"] > 0
print(f"train {len(train):,}  holdout {len(hold):,}")

# %% [markdown]
# ## Tuning grid (5-fold CV, 600k-carrier subsample of the training portion)
#
# Includes the class-imbalance option `scale_pos_weight`. Selection criterion: CV within-band AUC
# (differentiation among carriers of similar size), the target metric in the requirements.

# %%
GRID = [
    {"max_depth": d, "min_child_weight": m, "scale_pos_weight": w, "eta": 0.05, "subsample": 0.8,
     "colsample_bytree": 0.8, "lambda": 1.0}
    for d, m, w in product((3, 5, 7), (10, 100), (1, 5))
]
QUICK = bool(os.environ.get("V2_QUICK"))  # smoke-test mode: 2 configs, small CV sample
if QUICK:
    GRID = GRID[:2]
cv_rows = []
for params in GRID:
    t0 = time.time()
    res = cv_auc(train, FULL_FEATURES, params, folds=5, sample=100_000 if QUICK else 600_000)
    cv_rows.append({**params, **res, "seconds": round(time.time() - t0)})
    print(cv_rows[-1])
cv = pd.DataFrame(cv_rows).sort_values("cv_within_band_auc", ascending=False)
cv.to_csv(RESULTS / "06_tuning_cv.csv", index=False)

# Class weighting distorts probabilities; keep scale_pos_weight=1 unless weighting adds > 0.005.
best_any = cv.iloc[0]
best_unweighted = cv[cv["scale_pos_weight"] == 1].iloc[0]
chosen = best_any if best_any["cv_within_band_auc"] - best_unweighted["cv_within_band_auc"] > 0.005 \
    else best_unweighted
PARAMS = {k: (int(chosen[k]) if k in ("max_depth",) else float(chosen[k]))
          for k in ("max_depth", "min_child_weight", "scale_pos_weight", "eta", "subsample", "colsample_bytree",
                    "lambda")}
print("chosen parameters:", PARAMS)

# %% [markdown]
# ## Candidate models on the development holdout

# %%
boosters, scores = {}, {}


def run(name, fit_frame, features, eval_frame=hold, params=None):
    t0 = time.time()
    b = fit_xgb(fit_frame, features, params or PARAMS)
    boosters[name] = (b, list(features))
    scores[name] = pd.Series(predict_xgb(b, eval_frame, features), index=eval_frame.index)
    print(f"{name}: rounds {b.best_iteration + 1}, {time.time() - t0:.0f}s")
    return b


run("unified_full", train, FULL_FEATURES)
run("reduced_all", train, REDUCED_FEATURES)
run("sep_full_inspected", train[insp_tr], FULL_FEATURES)
run("sep_reduced_uninspected", train[~insp_tr], REDUCED_FEATURES)
for band in BANDS:
    run(f"band_full_{band}", train[train["fleet_band"] == band], FULL_FEATURES)

hold["xgb_unified"] = scores["unified_full"]
hold["xgb_reduced_all"] = scores["reduced_all"]
hold["xgb_per_band"] = pd.concat([scores[f"band_full_{b}"][hold["fleet_band"] == b] for b in BANDS])
hold["xgb_separate"] = np.where(insp_ho, scores["sep_full_inspected"], scores["sep_reduced_uninspected"])

pois = fit_poisson(train, FULL_FEATURES, {k: v for k, v in PARAMS.items() if k != "scale_pos_weight"})
hold["poisson_rate"], hold["xgb_poisson"] = predict_poisson(pois, hold, FULL_FEATURES)

baseline = pd.read_parquet(V2_DATA / "results_05_holdout_scores.parquet")
hold = hold.merge(baseline, on="dot_id", how="left").set_index(hold.index)

candidates = {
    "fleet_only": "p_fleet_only", "xgb_unified": "xgb_unified", "xgb_per_band": "xgb_per_band",
    "xgb_separate_pathways": "xgb_separate", "xgb_reduced_all": "xgb_reduced_all",
    "xgb_poisson": "xgb_poisson",
}
logit_cols = [c for c in baseline.columns if c.startswith("p_logit_full")]
best_logit = max(logit_cols, key=lambda c: within_band_auc(hold, c))
candidates["logistic_full"] = best_logit
table = pd.concat([headline(hold, col, name, ci=True) for name, col in candidates.items()], ignore_index=True)
table.to_csv(RESULTS / "06_candidates_holdout.csv", index=False)
print(table[["model", "population", "roc_auc", "auc_ci_low", "auc_ci_high", "within_band_auc",
             "auc_fleet_1", "auc_fleet_2-3", "auc_fleet_4-5", "auc_fleet_6-10", "brier",
             "top_decile_capture"]].round(4).to_string(index=False))

# %% [markdown]
# ### Pooled versus per-band, within each band (inspected and all)

# %%
rows = []
for band in BANDS:
    for pop_name, mask in (("all", np.ones(len(hold), bool)), ("inspected", insp_ho.to_numpy())):
        part = hold[mask & (hold["fleet_band"] == band).to_numpy()]
        rows.append({"fleet_band": band, "population": pop_name, "carriers": len(part),
                     "crash_carriers": int(part["crash_target"].sum()),
                     "pooled_auc": auc(part["crash_target"], part["xgb_unified"]),
                     "per_band_auc": auc(part["crash_target"], part["xgb_per_band"])})
pooled_vs_band = pd.DataFrame(rows)
pooled_vs_band["difference"] = pooled_vs_band["per_band_auc"] - pooled_vs_band["pooled_auc"]
pooled_vs_band.to_csv(RESULTS / "06_pooled_vs_per_band.csv", index=False)
print(pooled_vs_band.round(4).to_string(index=False))

# %% [markdown]
# ## Chronological check of the reduced-feature model
#
# Crash history and census fields exist for 2024, so the reduced model can be fit on 2024 outcomes
# (features as of 2024-01-01) and tested on 2025 outcomes (the development holdout carriers).

# %%
chrono = pd.read_parquet(V2_DATA / "chrono_2024.parquet")
chrono_fit = chrono[~chrono["dot_id"].isin(hold["dot_id"])]
b_chrono = fit_xgb(chrono_fit, REDUCED_FEATURES, PARAMS)
hold["xgb_reduced_chrono"] = predict_xgb(b_chrono, hold, REDUCED_FEATURES)
chrono_table = pd.concat([
    headline(hold, "xgb_reduced_all", "reduced: fit 2025 train, test 2025 holdout"),
    headline(hold, "xgb_reduced_chrono", "reduced: fit 2024 outcomes, test 2025 holdout"),
], ignore_index=True)
chrono_table.to_csv(RESULTS / "06_reduced_chronological.csv", index=False)
print(chrono_table[["model", "population", "roc_auc", "within_band_auc", "mean_predicted", "observed_rate"]]
      .round(4).to_string(index=False))

# %% [markdown]
# ## Ablation: drop one feature group at a time (unified model)

# %%
abl_rows = []
base_band = {b: auc(hold.loc[hold["fleet_band"] == b, "crash_target"], hold.loc[hold["fleet_band"] == b, "xgb_unified"])
             for b in BANDS}
base_band_insp = {b: auc(hold.loc[(hold["fleet_band"] == b) & insp_ho, "crash_target"],
                         hold.loc[(hold["fleet_band"] == b) & insp_ho, "xgb_unified"]) for b in BANDS}
for group in ["inspection_history", "out_of_service", "violation_detail", "crash_history", "fleet", "operations",
              "safety_trends", "data_sufficiency"]:
    feats = [f for f in FULL_FEATURES if f not in FEATURE_GROUPS[group]]
    b = fit_xgb(train, feats, PARAMS)
    p = pd.Series(predict_xgb(b, hold, feats), index=hold.index)
    for band in BANDS:
        m = hold["fleet_band"] == band
        abl_rows.append({
            "dropped_group": group, "fleet_band": band,
            "auc_change_all": auc(hold.loc[m, "crash_target"], p[m]) - base_band[band],
            "auc_change_inspected": auc(hold.loc[m & insp_ho, "crash_target"], p[m & insp_ho]) - base_band_insp[band],
        })
    print(group, "done")
ablation = pd.DataFrame(abl_rows)
ablation.to_csv(RESULTS / "06_ablation.csv", index=False)
print(ablation.pivot(index="dropped_group", columns="fleet_band", values="auc_change_inspected").round(4))

# %% [markdown]
# ## Census look-ahead sensitivity
#
# 1. Holdout AUC restricted to carriers whose latest MCS-150 filing is dated before the as-of date
#    (their census fields cannot reflect 2025 activity).
# 2. Unified model refit without the census fields most likely to change with recent activity
#    (mileage, mileage per truck, drivers, driver ratio).

# %%
volatile = ["mileage", "mileage_per_pu", "drivers", "driver_ratio", "missing_mileage", "missing_drivers"]
feats_nv = [f for f in FULL_FEATURES if f not in volatile]
b_nv = fit_xgb(train, feats_nv, PARAMS)
hold["xgb_no_volatile_census"] = predict_xgb(b_nv, hold, feats_nv)
stale = hold[~hold["census_after_as_of"]]
sens = pd.concat([
    headline(hold, "xgb_unified", "unified, all holdout"),
    headline(stale, "xgb_unified", "unified, census filed before as-of only"),
    headline(hold, "xgb_no_volatile_census", "unified without mileage/driver fields"),
], ignore_index=True)
sens.to_csv(RESULTS / "06_census_sensitivity.csv", index=False)
print(sens[["model", "population", "carriers", "roc_auc", "within_band_auc"]].round(4).to_string(index=False))

# %% [markdown]
# ## Select and save the V2 pathway models
#
# - Full pathway (carriers inspected in the prior 12 months): the candidate with the highest holdout
#   within-band AUC on inspected carriers among unified, per-band and separate.
# - Reduced pathway (no inspection in 12 months): highest within-band AUC on uninspected carriers among
#   unified, reduced-on-all and reduced-on-uninspected.

# %%
def wb(col, mask):
    return within_band_auc(hold[mask], col)


full_options = {"unified": wb("xgb_unified", insp_ho), "per_band": wb("xgb_per_band", insp_ho),
                "separate": wb("xgb_separate", insp_ho)}
reduced_options = {"unified": wb("xgb_unified", ~insp_ho), "reduced_all": wb("xgb_reduced_all", ~insp_ho),
                   "separate": wb("xgb_separate", ~insp_ho)}
full_choice = max(full_options, key=full_options.get)
reduced_choice = max(reduced_options, key=reduced_options.get)
print("full pathway:", full_options, "->", full_choice)
print("reduced pathway:", reduced_options, "->", reduced_choice)

extra = {"model_version": MODEL_VERSION, "trained_on": "dev_2025 training split (as of 2025-01-01, target 2025)"}
full_map = {"unified": "unified_full", "separate": "sep_full_inspected"}
reduced_map = {"unified": "unified_full", "reduced_all": "reduced_all", "separate": "sep_reduced_uninspected"}
selection = {"params": PARAMS, "seed": SEED, "full_options": full_options, "reduced_options": reduced_options}
if full_choice == "per_band":
    for band in BANDS:
        b, f = boosters[f"band_full_{band}"]
        save_booster(b, f"v2_full_band_{band.replace('-', '_')}", f, PARAMS, extra)
    selection["full"] = {"kind": "per_band",
                         "models": {band: f"v2_full_band_{band.replace('-', '_')}" for band in BANDS}}
else:
    b, f = boosters[full_map[full_choice]]
    save_booster(b, "v2_full", f, PARAMS, extra)
    selection["full"] = {"kind": "pooled", "models": {"all": "v2_full"}, "source": full_map[full_choice]}
b, f = boosters[reduced_map[reduced_choice]]
save_booster(b, "v2_reduced", f, PARAMS, extra)
selection["reduced"] = {"kind": "pooled", "models": {"all": "v2_reduced"}, "source": reduced_map[reduced_choice]}
save_booster(pois, "v2_poisson_challenger", FULL_FEATURES, PARAMS, extra)
save_selection(selection)

hold["v2_score"] = np.where(insp_ho, hold["xgb_per_band"] if full_choice == "per_band" else
                            hold[{"unified": "xgb_unified", "separate": "xgb_separate"}[full_choice]],
                            hold[{"unified": "xgb_unified", "reduced_all": "xgb_reduced_all",
                                  "separate": "xgb_separate"}[reduced_choice]])
final = headline(hold, "v2_score", "v2_selected", ci=True)
final.to_csv(RESULTS / "06_selected_holdout.csv", index=False)
print(final.round(4).to_string(index=False))
keep = ["dot_id", "fleet_band", "insp_band", "insp_12m", "crash_target", "crash_count_target", "census_after_as_of",
        "v2_score", "xgb_unified", "xgb_per_band", "xgb_separate", "xgb_reduced_all", "xgb_poisson", "poisson_rate",
        "p_fleet_only", best_logit]
hold[keep].to_parquet(V2_DATA / "results_06_holdout_scores.parquet", index=False)
(RESULTS / "06_notes.json").write_text(json.dumps({"best_logistic": best_logit}, indent=2))
