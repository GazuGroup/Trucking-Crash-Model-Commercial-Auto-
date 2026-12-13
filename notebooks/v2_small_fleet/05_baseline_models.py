# %% [markdown]
# # V2 Phase 3a: baselines and logistic regression
#
# Development data: features as of 2025-01-01, target = any FMCSA crash in 2025.
# Carrier-level 80/20 holdout stratified by fleet band and outcome (saved for notebooks 06-08).
#
# Models:
# - population event rate (constant) and fleet-band event rate;
# - fleet-size-only logistic regression (band dummies + log power units);
# - regularized logistic regression on the full feature set and on the reduced set.
#
# Every model is reported on three holdout populations: all eligible carriers, carriers inspected in
# the prior 12 months, and carriers not inspected.

# %%
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.v2.config import V2_DATA  # noqa: E402
from src.v2.features import FULL_FEATURES, REDUCED_FEATURES  # noqa: E402
from src.v2.metrics import headline, segment_table, standard_segments  # noqa: E402
from src.v2.train import (fit_fleet_only, fit_logistic, predict_fleet_only, predict_logistic,  # noqa: E402
                          split_dev)

RESULTS = V2_DATA / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

dev = pd.read_parquet(V2_DATA / "dev_2025.parquet")
train, hold = split_dev(dev)
pd.DataFrame({"dot_id": hold["dot_id"]}).to_parquet(V2_DATA / "dev_holdout_ids.parquet", index=False)
print(f"train {len(train):,}  holdout {len(hold):,}  crash rate {dev['crash_target'].mean():.4f}")

# %% [markdown]
# ## Fit baselines

# %%
hold["p_event_rate"] = train["crash_target"].mean()
band_rate = train.groupby("fleet_band")["crash_target"].mean()
hold["p_band_rate"] = hold["fleet_band"].map(band_rate)

fleet_model = fit_fleet_only(train)
hold["p_fleet_only"] = predict_fleet_only(fleet_model, hold)

logit_results = []
for C in (0.01, 0.1, 1.0):
    for name, feats in (("full", FULL_FEATURES), ("reduced", REDUCED_FEATURES)):
        model = fit_logistic(train, feats, C=C)
        col = f"p_logit_{name}_C{C}"
        hold[col] = predict_logistic(model, hold, feats)
        logit_results.append((name, C, col))

# %% [markdown]
# ## Holdout results

# %%
models = {"event_rate": "p_event_rate", "band_rate": "p_band_rate", "fleet_only": "p_fleet_only"}
models.update({f"logistic_{n}_C{C}": col for n, C, col in logit_results})
table = pd.concat([headline(hold, col, name) for name, col in models.items()], ignore_index=True)
table.to_csv(RESULTS / "05_baselines_holdout.csv", index=False)
cols = ["model", "population", "carriers", "observed_rate", "roc_auc", "within_band_auc", "pr_auc",
        "brier", "top_decile_capture"]
print(table[cols].round(4).to_string(index=False))

# %%
best = {}
for name in ("full", "reduced"):
    sub = table[(table["population"] == "all") & table["model"].str.startswith(f"logistic_{name}_")]
    best[name] = sub.sort_values("within_band_auc", ascending=False)["model"].iloc[0]
print("selected logistic regularization:", best)

seg = pd.concat([
    segment_table(hold, models[m], segments=standard_segments(hold), ci=True).assign(model=m)
    for m in ("fleet_only", best["full"], best["reduced"])
], ignore_index=True)
seg.to_csv(RESULTS / "05_baselines_segments.csv", index=False)
print(seg[["model", "segment", "carriers", "crash_carriers", "roc_auc", "auc_ci_low", "auc_ci_high"]]
      .round(4).to_string(index=False))

hold[["dot_id"] + list(models.values())].to_parquet(V2_DATA / "results_05_holdout_scores.parquet", index=False)
