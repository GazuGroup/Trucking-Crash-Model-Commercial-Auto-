"""Model fitting helpers for V2: baselines, logistic regression, XGBoost and the Poisson challenger."""

import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import MODELS, SEED
from .metrics import auc, within_band_auc

XGB_BASE = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "seed": SEED,
    "nthread": -1,
}


def split_dev(frame, holdout=0.20):
    """Carrier-level holdout stratified by fleet band and outcome. Each carrier appears once."""
    strata = frame["fleet_band"].astype(str) + "_" + frame["crash_target"].astype(str)
    train_idx, hold_idx = train_test_split(frame.index, test_size=holdout, random_state=SEED, stratify=strata)
    return frame.loc[train_idx].copy(), frame.loc[hold_idx].copy()


def _signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def logistic_pipeline(C=1.0):
    return make_pipeline(
        FunctionTransformer(_signed_log, feature_names_out="one-to-one"),
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=C, max_iter=500, solver="lbfgs"),
    )


def fit_logistic(train, features, C=1.0):
    model = logistic_pipeline(C)
    model.fit(train[features].to_numpy(dtype=float), train["crash_target"].to_numpy())
    return model


def predict_logistic(model, frame, features):
    return model.predict_proba(frame[features].to_numpy(dtype=float))[:, 1]


def fleet_only_features(frame):
    out = pd.DataFrame(index=frame.index)
    for band in ("2-3", "4-5", "6-10"):
        out[f"band_{band}"] = (frame["fleet_band"] == band).astype(float)
    out["log_power_units"] = np.log(frame["power_units"].astype(float))
    return out


def fit_fleet_only(train):
    X = fleet_only_features(train)
    model = LogisticRegression(max_iter=500).fit(X.to_numpy(), train["crash_target"].to_numpy())
    return model


def predict_fleet_only(model, frame):
    return model.predict_proba(fleet_only_features(frame).to_numpy())[:, 1]


def dmatrix(frame, features, label=None, base_margin=None):
    return xgb.DMatrix(frame[features].to_numpy(dtype=float), label=label, feature_names=list(features),
                       base_margin=base_margin)


def fit_xgb(train, features, params, valid_fraction=0.15, num_rounds=2000, early_stopping=50, target="crash_target"):
    """Fit with early stopping on an inner validation split carved from `train`."""
    inner_train, inner_valid = train_test_split(train, test_size=valid_fraction, random_state=SEED,
                                                stratify=train[target].clip(upper=1))
    p = {**XGB_BASE, **params}
    dtrain = dmatrix(inner_train, features, inner_train[target])
    dvalid = dmatrix(inner_valid, features, inner_valid[target])
    booster = xgb.train(p, dtrain, num_boost_round=num_rounds, evals=[(dvalid, "valid")],
                        early_stopping_rounds=early_stopping, verbose_eval=False)
    return booster


def predict_xgb(booster, frame, features, base_margin=None):
    d = dmatrix(frame, features, base_margin=base_margin)
    return booster.predict(d, iteration_range=(0, booster.best_iteration + 1))


def cv_auc(train, features, params, folds=5, sample=None):
    """Stratified k-fold on the training portion (one row per carrier, so folds are carrier-grouped).
    Returns mean/std of overall AUC, mean within-band AUC and mean boosting rounds."""
    data = train.sample(n=sample, random_state=SEED) if sample and sample < len(train) else train
    strata = data["fleet_band"].astype(str) + "_" + data["crash_target"].astype(str)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    overall, within, rounds = [], [], []
    for fit_idx, val_idx in skf.split(data, strata):
        fit_part, val_part = data.iloc[fit_idx], data.iloc[val_idx].copy()
        booster = fit_xgb(fit_part, features, params)
        val_part["_p"] = predict_xgb(booster, val_part, features)
        overall.append(auc(val_part["crash_target"], val_part["_p"]))
        within.append(within_band_auc(val_part, "_p"))
        rounds.append(booster.best_iteration + 1)
    return {"cv_auc": float(np.mean(overall)), "cv_auc_std": float(np.std(overall)),
            "cv_within_band_auc": float(np.mean(within)), "cv_rounds": float(np.mean(rounds))}


def fit_poisson(train, features, params):
    """Crash count with log(power units) as exposure offset. Exploratory: power units are current filings."""
    offset_train = np.log(train["power_units"].astype(float).to_numpy())
    inner_train, inner_valid = train_test_split(train.assign(_offset=offset_train), test_size=0.15,
                                                random_state=SEED, stratify=train["crash_target"])
    p = {**XGB_BASE, "objective": "count:poisson", "eval_metric": "poisson-nloglik", **params}
    dtrain = dmatrix(inner_train, features, inner_train["crash_count_target"], inner_train["_offset"].to_numpy())
    dvalid = dmatrix(inner_valid, features, inner_valid["crash_count_target"], inner_valid["_offset"].to_numpy())
    return xgb.train(p, dtrain, num_boost_round=2000, evals=[(dvalid, "valid")], early_stopping_rounds=50,
                     verbose_eval=False)


def predict_poisson(booster, frame, features):
    """Returns (expected crashes, implied probability of at least one crash)."""
    offset = np.log(frame["power_units"].astype(float).to_numpy())
    rate = predict_xgb(booster, frame, features, base_margin=offset)
    return rate, 1.0 - np.exp(-rate)


def save_booster(booster, name, features, params, extra=None):
    MODELS.mkdir(parents=True, exist_ok=True)
    booster.save_model(MODELS / f"{name}.json")
    meta = {"features": list(features), "params": params, "best_iteration": int(booster.best_iteration),
            "seed": SEED, **(extra or {})}
    (MODELS / f"{name}_meta.json").write_text(json.dumps(meta, indent=2))


def load_booster(name):
    booster = xgb.Booster()
    booster.load_model(MODELS / f"{name}.json")
    meta = json.loads((MODELS / f"{name}_meta.json").read_text())
    booster.best_iteration = meta["best_iteration"]
    return booster, meta


SELECTION_PATH = MODELS / "selection.json"
BANDS = ("1", "2-3", "4-5", "6-10")


def save_selection(selection):
    """selection: {pathway: {"kind": "pooled" | "per_band", "models": {"all" or band: booster name}}}"""
    MODELS.mkdir(parents=True, exist_ok=True)
    SELECTION_PATH.write_text(json.dumps(selection, indent=2))


def load_pathways():
    """Load the frozen pathway models: {pathway: {"kind", "models": {key: (booster, meta)}}}."""
    selection = json.loads(SELECTION_PATH.read_text())
    return {name: {"kind": spec["kind"], "models": {k: load_booster(v) for k, v in spec["models"].items()}}
            for name, spec in selection.items() if isinstance(spec, dict) and "models" in spec}


def _pathway_parts(pathway, frame):
    if pathway["kind"] == "pooled":
        booster, meta = pathway["models"]["all"]
        yield frame.index, booster, meta["features"]
    else:
        for band, (booster, meta) in pathway["models"].items():
            idx = frame.index[frame["fleet_band"] == band]
            if len(idx):
                yield idx, booster, meta["features"]


def predict_pathway(pathway, frame):
    out = pd.Series(np.nan, index=frame.index)
    for idx, booster, features in _pathway_parts(pathway, frame):
        out.loc[idx] = predict_xgb(booster, frame.loc[idx], features)
    return out.to_numpy()


def contributions_pathway(pathway, frame):
    """SHAP contributions (TreeSHAP via pred_contribs). Returns DataFrame with feature columns
    (union over band models, zero where a feature is not used) plus 'bias'."""
    parts = []
    for idx, booster, features in _pathway_parts(pathway, frame):
        d = dmatrix(frame.loc[idx], features)
        c = booster.predict(d, pred_contribs=True, iteration_range=(0, booster.best_iteration + 1))
        parts.append(pd.DataFrame(c, index=idx, columns=list(features) + ["bias"]))
    return pd.concat(parts).reindex(frame.index).fillna(0.0) if parts else pd.DataFrame(index=frame.index)
