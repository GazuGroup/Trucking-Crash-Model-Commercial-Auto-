# %% [markdown]
# # V2 Phase 4a: freeze decision rules, then score the locked 2026 test once
#
# Order matters:
# 1. Freeze the review rule and risk categories from the development holdout only, and record a hash
#    of every frozen model file.
# 2. Score the 2026 test (features as of 2026-01-01, outcome = any FMCSA crash 1 Jan to 23 Nov 2026).
#    The 2026 outcome is partial-year and provisional. Nothing below feeds back into the model.
# 3. Compare V1 and V2 only on 2026, only on carriers both can score, at equal review volumes.

# %%
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.v2.config import MODELS, PROCESSED, V2_DATA  # noqa: E402
from src.v2.metrics import (REVIEW_SHARES, headline, segment_table, standard_segments, summary,  # noqa: E402
                            volume_table, within_band_auc)
from src.v2.train import SELECTION_PATH, load_pathways, predict_pathway  # noqa: E402

RESULTS = V2_DATA / "results"
FREEZE_PATH = MODELS / "decision_rules.json"

# %% [markdown]
# ## 1. Freeze decision rules on the development holdout

# %%
hold = pd.read_parquet(V2_DATA / "results_06_holdout_scores.parquet")
dev_cutoffs = {f"top_{int(s * 100)}pct": float(np.quantile(hold["v2_score"], 1 - s)) for s in REVIEW_SHARES}
model_files = sorted(MODELS.glob("v2_*.json")) + [SELECTION_PATH, MODELS / "feature_priors.json"]
rules = {
    "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "review_rule": "review_flag = risk_percentile >= 90 (top 10% of the eligible scoring population)",
    "default_review_share": 0.10,
    "risk_categories": {"Low": [0, 50], "Moderate": [50, 75], "Elevated": [75, 90], "High": [90, 100]},
    "percentile_reference": "eligible small-fleet population of the prediction year",
    "dev_holdout_probability_cutoffs": dev_cutoffs,
    "model_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in model_files
                     if p.exists() and not p.name.endswith("_meta.json")},
}
if FREEZE_PATH.exists():
    previous = json.loads(FREEZE_PATH.read_text())
    assert previous["model_sha256"] == rules["model_sha256"], "models changed after the rules were frozen"
    rules = previous
else:
    FREEZE_PATH.write_text(json.dumps(rules, indent=2))
print(json.dumps(rules, indent=2))

# %% [markdown]
# ## 2. Score the locked 2026 test

# %%
test = pd.read_parquet(V2_DATA / "test_2026.parquet")
pathways = load_pathways()
inspected = test["insp_12m"] > 0
test["v2_full_score"] = predict_pathway(pathways["full"], test)
test["v2_reduced_score"] = predict_pathway(pathways["reduced"], test)
test["v2_score"] = np.where(inspected, test["v2_full_score"], test["v2_reduced_score"])
test["scoring_method"] = np.where(inspected, "full", "reduced")
test["risk_percentile"] = test["v2_score"].rank(pct=True, method="average") * 100
test["review_flag"] = (test["risk_percentile"] >= 90).astype(int)

v1 = pd.read_parquet(PROCESSED / "crash_predictions_2026.parquet")
test = test.merge(v1[["dot_id", "predicted_probability_2026"]].rename(columns={"predicted_probability_2026": "v1_score"}),
                  on="dot_id", how="left")
test["v1_scored"] = test["v1_score"].notna()
test[["dot_id", "fleet_band", "insp_band", "insp_12m", "crash_target", "crash_count_target", "census_after_as_of",
      "v2_score", "v2_full_score", "v2_reduced_score", "scoring_method", "risk_percentile", "review_flag",
      "v1_score", "v1_scored"]].to_parquet(V2_DATA / "results_07_test_scores.parquet", index=False)
print(f"2026 eligible {len(test):,}; crash rate {test['crash_target'].mean():.4f}; "
      f"V2 scored {test['v2_score'].notna().mean():.1%}; V1 scored {test['v1_scored'].mean():.1%}")

# %% [markdown]
# ### Coverage

# %%
coverage = pd.DataFrame([
    {"model": "V1", "eligible_carriers": len(test), "scored": int(test["v1_scored"].sum()),
     "coverage": test["v1_scored"].mean(),
     "crash_carriers_covered": test.loc[test["v1_scored"], "crash_target"].sum() / test["crash_target"].sum()},
    {"model": "V2", "eligible_carriers": len(test), "scored": int(test["v2_score"].notna().sum()),
     "coverage": test["v2_score"].notna().mean(),
     "crash_carriers_covered": test.loc[test["v2_score"].notna(), "crash_target"].sum() / test["crash_target"].sum()},
])
coverage.to_csv(RESULTS / "07_coverage.csv", index=False)
print(coverage.round(4).to_string(index=False))

# %% [markdown]
# ### V2 on the full eligible population, and by segment

# %%
full_table = headline(test, "v2_score", "V2", ci=True)
full_table.to_csv(RESULTS / "07_test_v2_full_population.csv", index=False)
seg_full = segment_table(test, "v2_score", segments=standard_segments(test), ci=True)
seg_full.to_csv(RESULTS / "07_test_v2_segments_full.csv", index=False)
print(full_table.round(4).to_string(index=False))
print(seg_full[["segment", "carriers", "crash_carriers", "roc_auc", "auc_ci_low", "auc_ci_high", "top_decile_capture"]]
      .round(4).to_string(index=False))

# %% [markdown]
# ### V1 versus V2 on the common population (carriers both score)

# %%
common = test[test["v1_scored"]].copy()
rows = []
for name, col in (("V1", "v1_score"), ("V2", "v2_score")):
    row = {"model": name}
    row.update(summary(common["crash_target"], common[col], ci=True))
    row["within_band_auc"] = within_band_auc(common, col)
    rows.append(row)
common_table = pd.DataFrame(rows)
common_table.to_csv(RESULTS / "07_test_common_v1_v2.csv", index=False)
print(common_table.round(4).to_string(index=False))

seg_common = pd.concat([
    segment_table(common, col, segments=standard_segments(common), ci=True).assign(model=name)
    for name, col in (("V1", "v1_score"), ("V2", "v2_score"))
], ignore_index=True)
seg_common.to_csv(RESULTS / "07_test_segments_common.csv", index=False)
print(seg_common.pivot(index="segment", columns="model", values="roc_auc").round(4))

volumes = pd.concat([
    volume_table(common["crash_target"], common[col], shares=(0.05, 0.10, 0.15, 0.20, 0.25)).assign(model=name)
    for name, col in (("V1", "v1_score"), ("V2", "v2_score"))
], ignore_index=True)
volumes.to_csv(RESULTS / "07_test_common_equal_volume.csv", index=False)
print(volumes[["model", "review_share", "flagged", "crash_carriers_identified", "sensitivity", "precision",
               "lift_vs_random"]].round(4).to_string(index=False))

# %% [markdown]
# ### Sensitivity: carriers whose census filing predates the as-of date

# %%
stale = test[~test["census_after_as_of"]]
sens = headline(stale, "v2_score", "V2, census filed before 2026-01-01")
sens.to_csv(RESULTS / "07_test_census_sensitivity.csv", index=False)
print(sens[["population", "carriers", "roc_auc", "within_band_auc"]].round(4).to_string(index=False))
