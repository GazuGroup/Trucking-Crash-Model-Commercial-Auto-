"""Evaluation metrics for V2 (and V1 on the same carriers)."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

REVIEW_SHARES = (0.05, 0.10, 0.15, 0.20)


def auc(y, p):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, np.asarray(p, dtype=float)))


def auc_ci(y, p, n_boot=200, seed=42, max_rows=400_000):
    """Percentile bootstrap 95% interval. Large segments are subsampled for speed."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y)
    size = min(n, max_rows)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size)
        if y[idx].min() == y[idx].max():
            continue
        values.append(roc_auc_score(y[idx], p[idx]))
    if not values:
        return (np.nan, np.nan)
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def capture_at_share(y, p, share):
    """Share of positives among the top `share` of carriers by score."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    k = max(1, int(round(len(p) * share)))
    order = np.argsort(-p, kind="stable")[:k]
    positives = y.sum()
    return float(y[order].sum() / positives) if positives else np.nan


def summary(y, p, ci=True, n_boot=200):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    a = auc(y, p)
    lo, hi = auc_ci(y, p, n_boot=n_boot) if ci and not np.isnan(a) else (np.nan, np.nan)
    base = float(y.mean()) if len(y) else np.nan
    top10 = capture_at_share(y, p, 0.10) if y.sum() else np.nan
    return {
        "carriers": int(len(y)),
        "crash_carriers": int(y.sum()),
        "observed_rate": base,
        "mean_predicted": float(p.mean()) if len(p) else np.nan,
        "roc_auc": a,
        "auc_ci_low": lo,
        "auc_ci_high": hi,
        "gini": 2 * a - 1 if not np.isnan(a) else np.nan,
        "pr_auc": float(average_precision_score(y, p)) if y.sum() else np.nan,
        "brier": float(brier_score_loss(y, np.clip(p, 0, 1))) if len(y) else np.nan,
        "top_decile_capture": top10,
        "top_quintile_capture": capture_at_share(y, p, 0.20) if y.sum() else np.nan,
        "top_decile_lift": top10 / 0.10 if not np.isnan(top10) else np.nan,
    }


def decile_table(y, p):
    frame = pd.DataFrame({"y": np.asarray(y).astype(int), "p": np.asarray(p, dtype=float)})
    frame["decile"] = pd.qcut(frame["p"].rank(method="first"), 10, labels=False) + 1
    base = frame["y"].mean()
    out = frame.groupby("decile").agg(carriers=("y", "size"), crash_carriers=("y", "sum"),
                                      observed_rate=("y", "mean"), mean_predicted=("p", "mean"))
    out["lift"] = out["observed_rate"] / base
    out["share_of_crashes"] = out["crash_carriers"] / frame["y"].sum()
    return out.reset_index().sort_values("decile", ascending=False)


def calibration_table(y, p, bins=10):
    frame = pd.DataFrame({"y": np.asarray(y).astype(int), "p": np.asarray(p, dtype=float)})
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), bins, labels=False) + 1
    return frame.groupby("bin").agg(carriers=("y", "size"), mean_predicted=("p", "mean"),
                                    observed_rate=("y", "mean")).reset_index()


def _flag_row(y, flagged, label, value):
    y = np.asarray(y).astype(int)
    flagged = np.asarray(flagged, dtype=bool)
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    fn = int((~flagged & (y == 1)).sum())
    tn = int((~flagged & (y == 0)).sum())
    base = y.mean() if len(y) else np.nan
    precision = tp / (tp + fp) if tp + fp else np.nan
    return {
        label: value,
        "flagged": int(flagged.sum()),
        "share_flagged": float(flagged.mean()) if len(y) else np.nan,
        "crash_carriers_identified": tp,
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "false_positive_rate": fp / (fp + tn) if fp + tn else np.nan,
        "precision": precision,
        "lift_vs_random": precision / base if base and not np.isnan(precision) else np.nan,
    }


def threshold_table(y, p, thresholds):
    p = np.asarray(p, dtype=float)
    return pd.DataFrame([_flag_row(y, p >= t, "threshold", t) for t in thresholds])


def volume_table(y, p, shares=REVIEW_SHARES):
    """Review the top `share` of carriers by score. Ties broken by position, so volumes are exact."""
    p = np.asarray(p, dtype=float)
    rows = []
    order = np.argsort(-p, kind="stable")
    for share in shares:
        k = int(round(len(p) * share))
        flagged = np.zeros(len(p), dtype=bool)
        flagged[order[:k]] = True
        row = _flag_row(y, flagged, "review_share", share)
        row["score_cutoff"] = float(p[order[k - 1]]) if k else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def segment_table(frame, score_col, target_col="crash_target", segments=None, ci=True, n_boot=100):
    rows = []
    for name, mask in segments.items():
        part = frame[mask]
        if len(part) == 0:
            continue
        row = {"segment": name}
        row.update(summary(part[target_col], part[score_col], ci=ci, n_boot=n_boot))
        rows.append(row)
    return pd.DataFrame(rows)


def standard_segments(frame):
    segs = {"all": np.ones(len(frame), dtype=bool)}
    for band in ("1", "2-3", "4-5", "6-10"):
        segs[f"fleet {band}"] = (frame["fleet_band"] == band).to_numpy()
    for band in ("0", "1-2", "3-5", "6+"):
        segs[f"inspections {band}"] = (frame["insp_band"] == band).to_numpy()
    return segs


def headline(frame, score_col, model, target_col="crash_target", ci=False):
    """One row per population: all eligible, inspected in prior 12 months, not inspected."""
    rows = []
    inspected = frame["insp_12m"] > 0
    for population, mask in (("all", np.ones(len(frame), dtype=bool)), ("inspected", inspected),
                             ("not_inspected", ~inspected)):
        part = frame[mask]
        row = {"model": model, "population": population}
        row.update(summary(part[target_col], part[score_col], ci=ci))
        row["within_band_auc"] = within_band_auc(part, score_col, target_col)
        for band in ("1", "2-3", "4-5", "6-10"):
            sub = part[part["fleet_band"] == band]
            row[f"auc_fleet_{band}"] = auc(sub[target_col], sub[score_col])
        rows.append(row)
    return pd.DataFrame(rows)


def within_band_auc(frame, score_col, target_col="crash_target"):
    """Mean AUC across fleet bands, weighted by crash carriers. Measures differentiation among
    carriers of similar size rather than across sizes."""
    values, weights = [], []
    for band in ("1", "2-3", "4-5", "6-10"):
        part = frame[frame["fleet_band"] == band]
        a = auc(part[target_col], part[score_col])
        if not np.isnan(a):
            values.append(a)
            weights.append(part[target_col].sum())
    return float(np.average(values, weights=weights)) if values else np.nan
