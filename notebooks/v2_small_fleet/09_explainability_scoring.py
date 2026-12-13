# %% [markdown]
# # V2 Phase 5: population scoring and explainability
#
# 1. Score every eligible small-fleet carrier for 2026 with the frozen models (`src/v2/scoring.py`),
#    writing `data/processed/v2/scores_2026.parquet` and the percentile reference used for single-carrier
#    scoring.
# 2. Global explanation: mean absolute SHAP contribution (TreeSHAP, XGBoost `pred_contribs`) by feature
#    and feature group, for each pathway.
# 3. Distribution of scoring status, data sufficiency, risk category, and the observed 2026 (partial
#    year) crash rate by category.
#
# Scores rank relative crash likelihood from FMCSA records. They are not findings of unsafe operation,
# not crash causes, and not claim probabilities.

# %%
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.v2.config import V2_DATA  # noqa: E402
from src.v2.features import FEATURE_GROUPS  # noqa: E402
from src.v2.scoring import FEATURE_LABELS, score_population  # noqa: E402
from src.v2.train import contributions_pathway, load_pathways  # noqa: E402

RESULTS = V2_DATA / "results"

# %%
scores = score_population(2026)
print(scores["scoring_status"].value_counts())
print(scores["scoring_method"].value_counts())

# %% [markdown]
# ## Status, sufficiency and categories

# %%
test = pd.read_parquet(V2_DATA / "results_07_test_scores.parquet")[["dot_id", "crash_target", "v2_score"]]
merged = scores.merge(test, left_on="usdot_number", right_on="dot_id", how="left")
assert (merged["crash_probability"] - merged["v2_score"]).abs().max() < 1e-5, "scoring module differs from notebook 07"

status = merged.groupby(["scoring_status", "scoring_method", "data_sufficiency"]).agg(
    carriers=("usdot_number", "size"), crash_rate_2026=("crash_target", "mean")).reset_index()
status.to_csv(RESULTS / "09_status_sufficiency.csv", index=False)
print(status.round(4).to_string(index=False))

cats = merged.groupby("risk_category").agg(
    carriers=("usdot_number", "size"), mean_probability=("crash_probability", "mean"),
    crash_rate_2026=("crash_target", "mean"), crash_carriers=("crash_target", "sum")).reindex(
    ["Low", "Moderate", "Elevated", "High"]).reset_index()
cats["share_of_crash_carriers"] = cats["crash_carriers"] / cats["crash_carriers"].sum()
cats.to_csv(RESULTS / "09_risk_categories.csv", index=False)
print(cats.round(4).to_string(index=False))

# %% [markdown]
# ## Global SHAP importance by pathway (200k-carrier sample per pathway)

# %%
features = pd.read_parquet(V2_DATA / "test_2026.parquet")
pathways = load_pathways()
group_of = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
rows = []
for method, mask in (("full", features["insp_12m"] > 0), ("reduced", features["insp_12m"] == 0)):
    part = features[mask].sample(n=min(200_000, int(mask.sum())), random_state=42)
    contribs = contributions_pathway(pathways[method], part).drop(columns="bias")
    imp = contribs.abs().mean().sort_values(ascending=False)
    for feat, value in imp.items():
        rows.append({"pathway": method, "feature": feat, "label": FEATURE_LABELS.get(feat, feat),
                     "group": group_of.get(feat, "other"), "mean_abs_shap": value})
importance = pd.DataFrame(rows)
importance.to_csv(RESULTS / "09_shap_importance.csv", index=False)
for method in ("full", "reduced"):
    sub = importance[importance["pathway"] == method]
    print(method)
    print(sub.head(15)[["label", "group", "mean_abs_shap"]].round(4).to_string(index=False))
    print(sub.groupby("group")["mean_abs_shap"].sum().sort_values(ascending=False).round(4))

# %% [markdown]
# ## Example outputs (one per category, full and reduced pathway)

# %%
examples = (scores[scores["scoring_status"] == "scored"]
            .groupby(["scoring_method", "risk_category"], group_keys=False)
            .apply(lambda g: g.sample(1, random_state=7)))
examples.to_csv(RESULTS / "09_example_outputs.csv", index=False)
with pd.option_context("display.max_colwidth", 160, "display.width", 250):
    print(examples[["fleet_size_band", "crash_probability", "risk_percentile", "risk_category",
                    "scoring_method", "data_sufficiency", "top_risk_factors"]].to_string(index=False))
