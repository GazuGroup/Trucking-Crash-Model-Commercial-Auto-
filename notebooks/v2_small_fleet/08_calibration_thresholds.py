# %% [markdown]
# # V2 Phase 4b: calibration and review thresholds
#
# - Calibration and decile tables on the development holdout (where thresholds were chosen) and on
#   the 2026 test (provisional, partial year: expected crash rates are for a full year, so observed
#   2026 rates run about 10% low by construction).
# - Review-volume strategies (top 5/10/15/20%) and fixed-probability thresholds, both chosen on the
#   development holdout, with the same rules shown on 2026.
# - The V1 25% probability alert is shown for reference only; it is not carried over to V2.

# %%
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.v2.config import MODELS, V2_DATA  # noqa: E402
from src.v2.metrics import (REVIEW_SHARES, calibration_table, decile_table, threshold_table,  # noqa: E402
                            volume_table)

RESULTS = V2_DATA / "results"
rules = json.loads((MODELS / "decision_rules.json").read_text())
hold = pd.read_parquet(V2_DATA / "results_06_holdout_scores.parquet")
test = pd.read_parquet(V2_DATA / "results_07_test_scores.parquet")

# %% [markdown]
# ## Calibration and deciles

# %%
tables = []
for name, frame in (("dev_holdout", hold), ("test_2026", test)):
    cal = calibration_table(frame["crash_target"], frame["v2_score"]).assign(dataset=name)
    dec = decile_table(frame["crash_target"], frame["v2_score"]).assign(dataset=name)
    cal.to_csv(RESULTS / f"08_calibration_{name}.csv", index=False)
    dec.to_csv(RESULTS / f"08_deciles_{name}.csv", index=False)
    print(name)
    print(dec.round(4).to_string(index=False))
    for band in ("1", "2-3", "4-5", "6-10"):
        part = frame[frame["fleet_band"] == band]
        tables.append({"dataset": name, "fleet_band": band, "carriers": len(part),
                       "observed_rate": part["crash_target"].mean(), "mean_predicted": part["v2_score"].mean()})
band_cal = pd.DataFrame(tables)
band_cal["observed_to_predicted"] = band_cal["observed_rate"] / band_cal["mean_predicted"]
band_cal.to_csv(RESULTS / "08_calibration_by_band.csv", index=False)
print(band_cal.round(4).to_string(index=False))

# %% [markdown]
# ## Review-volume strategies
#
# Volume rule = review the top X% of the population by V2 score. On 2026 the same rule is applied to
# the 2026 ranking (percentile rule) and, separately, using the probability cutoff frozen on the
# development holdout (fixed-cutoff rule), which shows how the flag volume drifts year to year.

# %%
vol_dev = volume_table(hold["crash_target"], hold["v2_score"]).assign(dataset="dev_holdout", rule="top share")
vol_test = volume_table(test["crash_target"], test["v2_score"]).assign(dataset="test_2026", rule="top share")
fixed = threshold_table(test["crash_target"], test["v2_score"], list(rules["dev_holdout_probability_cutoffs"].values()))
fixed["rule"] = "dev cutoff for " + pd.Series(list(rules["dev_holdout_probability_cutoffs"].keys()))
fixed["dataset"] = "test_2026"
volumes = pd.concat([vol_dev, vol_test, fixed], ignore_index=True)
volumes.to_csv(RESULTS / "08_review_volumes.csv", index=False)
print(volumes[["dataset", "rule", "review_share", "threshold", "flagged", "share_flagged", "sensitivity",
               "specificity", "precision", "false_positive_rate", "lift_vs_random"]].round(4).to_string(index=False))

# %% [markdown]
# ## Fixed probability thresholds (reference)

# %%
grid = [0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
probs = pd.concat([
    threshold_table(hold["crash_target"], hold["v2_score"], grid).assign(dataset="dev_holdout"),
    threshold_table(test["crash_target"], test["v2_score"], grid).assign(dataset="test_2026"),
], ignore_index=True)
probs.to_csv(RESULTS / "08_probability_thresholds.csv", index=False)
print(probs[["dataset", "threshold", "share_flagged", "sensitivity", "precision", "lift_vs_random"]]
      .round(4).to_string(index=False))

# %% [markdown]
# ## Review volume by fleet band at the default 10% rule (2026)

# %%
flag_mix = test.groupby("fleet_band").agg(carriers=("dot_id", "size"), flagged=("review_flag", "sum"),
                                          crash_carriers=("crash_target", "sum"))
flag_mix["flag_rate"] = flag_mix["flagged"] / flag_mix["carriers"]
flag_mix["crash_carriers_flagged"] = test[test["review_flag"] == 1].groupby("fleet_band")["crash_target"].sum()
flag_mix["recall"] = flag_mix["crash_carriers_flagged"] / flag_mix["crash_carriers"]
flag_mix.reset_index().to_csv(RESULTS / "08_flags_by_band_2026.csv", index=False)
print(flag_mix.round(4))
