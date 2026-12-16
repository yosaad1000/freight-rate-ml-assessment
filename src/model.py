"""LightGBM training and scoring.

The booster predicts posted_rate in dollars and is trained with an absolute-error
objective, so a handful of extreme rates do not dominate the fit. It is only
applied on days that are not quote-following. On quote-following days the
prediction is distance times quote_signal, which has no fitted parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import (
    MODEL_FEATURES,
    design_matrix,
    fit_medians,
    quote_baseline,
)

LGB_PARAMS = {
    "objective": "regression_l1",
    "metric": "mae",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 40,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbosity": -1,
    "seed": 42,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 4,
    "feature_fraction_seed": 42,
    "bagging_seed": 42,
    "data_random_seed": 42,
}


@dataclass
class FittedModel:
    booster: lgb.Booster
    weight_median: float
    market_median: float
    features: list
    best_iteration: int
    target: str = "rate"

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = design_matrix(frame, self.features, self.weight_median, self.market_median)
        raw = np.asarray(self.booster.predict(matrix), dtype=float)
        if self.target == "log":
            return np.exp(raw)
        return raw


def fit_model(
    train_df: pd.DataFrame,
    features: list | None = None,
    valid_df: pd.DataFrame | None = None,
    num_boost_round: int = 2000,
    early_stopping_rounds: int | None = 50,
    medians: dict | None = None,
) -> FittedModel:
    features = list(features or MODEL_FEATURES)
    stats = medians or fit_medians(train_df)
    train_x = design_matrix(train_df, features, stats["weight_median"], stats["market_median"])
    train_y = train_df["posted_rate"].to_numpy(dtype=float)
    train_set = lgb.Dataset(
        train_x,
        label=train_y,
        categorical_feature=["equipment"] if "equipment" in features else None,
        free_raw_data=False,
    )
    valid_sets = [train_set]
    valid_names = ["train"]
    callbacks = [lgb.log_evaluation(period=0)]
    if valid_df is not None:
        valid_x = design_matrix(valid_df, features, stats["weight_median"], stats["market_median"])
        valid_y = valid_df["posted_rate"].to_numpy(dtype=float)
        valid_set = lgb.Dataset(
            valid_x,
            label=valid_y,
            categorical_feature=["equipment"] if "equipment" in features else None,
            reference=train_set,
            free_raw_data=False,
        )
        valid_sets.append(valid_set)
        valid_names.append("valid")
        if early_stopping_rounds:
            callbacks.append(lgb.early_stopping(early_stopping_rounds, verbose=False))
    booster = lgb.train(
        LGB_PARAMS,
        train_set,
        num_boost_round=num_boost_round,
        valid_sets=valid_sets,
        valid_names=valid_names,
        callbacks=callbacks,
    )
    iteration = int(booster.best_iteration or booster.num_trees())
    return FittedModel(
        booster=booster,
        weight_median=float(stats["weight_median"]),
        market_median=float(stats["market_median"]),
        features=features,
        best_iteration=iteration,
    )


def regression_metrics(y_true, y_pred) -> dict:
    y = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    err = y - pred
    absolute = np.abs(err)
    total = float(np.sum((y - y.mean()) ** 2))
    residual = float(np.sum(err ** 2))
    return {
        "n": int(y.size),
        "mae": float(absolute.mean()),
        "medae": float(np.median(absolute)),
        "mape": float(np.mean(absolute / y)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1.0 - residual / total) if total > 0 else None,
        "bias_actual_minus_predicted": float(err.mean()),
        "mean_actual": float(y.mean()),
        "mean_predicted": float(pred.mean()),
        "ae_p90": float(np.percentile(absolute, 90)),
        "ae_p95": float(np.percentile(absolute, 95)),
        "ae_p99": float(np.percentile(absolute, 99)),
        "share_ae_over_500": float(np.mean(absolute > 500)),
        "share_ae_over_1000": float(np.mean(absolute > 1000)),
    }


def metric_row(name: str, metrics: dict, **extra) -> dict:
    row = {"name": name, **metrics}
    row.update(extra)
    return row


def slice_metrics(frame: pd.DataFrame, pred: np.ndarray, column: str, order: list | None = None) -> list:
    table = pd.DataFrame({
        "posted_rate": frame["posted_rate"].to_numpy(dtype=float),
        "slice": frame[column].astype(str).to_numpy(),
        "pred": np.asarray(pred, dtype=float),
    })
    keys = order if order is not None else sorted(table["slice"].unique())
    rows = []
    for name in keys:
        sub = table[table["slice"] == str(name)]
        if sub.empty:
            continue
        row = regression_metrics(sub["posted_rate"], sub["pred"])
        row["slice"] = str(name)
        rows.append(row)
    return rows


def distance_band(distance: pd.Series) -> pd.Series:
    return pd.cut(
        distance,
        [0, 500, 1000, 1500, 2000, 10000],
        labels=["0-500", "500-1000", "1000-1500", "1500-2000", "2000+"],
        include_lowest=True,
    )


def gain_table(model: FittedModel) -> list:
    gain = model.booster.feature_importance(importance_type="gain")
    names = list(model.booster.feature_name())
    total = float(np.sum(gain)) or 1.0
    rows = [
        {"feature": name, "gain": float(value), "share": float(value) / total}
        for name, value in zip(names, gain)
    ]
    rows.sort(key=lambda row: -row["gain"])
    return rows


def fit_fixed_log_model(
    train_df: pd.DataFrame,
    features: list,
    num_boost_round: int,
    medians: dict | None = None,
) -> FittedModel:
    """LightGBM absolute error on log(posted_rate), for a fixed number of trees.

    The round count is chosen before this fit, from the rolling folds. There is
    no early-stopping slice here, because the caller is refitting on every
    labeled row through 31 October.
    """
    if num_boost_round < 1:
        raise ValueError("num_boost_round must be positive")
    stats = medians or fit_medians(train_df)
    train_x = design_matrix(train_df, features, stats["weight_median"], stats["market_median"])
    train_y = np.log(train_df["posted_rate"].to_numpy(dtype=float))
    if not np.isfinite(train_y).all():
        raise ValueError("log target is not finite")
    params = dict(LGB_PARAMS)
    params["objective"] = "regression_l1"
    params["metric"] = "mae"
    train_set = lgb.Dataset(
        train_x,
        label=train_y,
        categorical_feature=["equipment"] if "equipment" in features else None,
        free_raw_data=False,
    )
    booster = lgb.train(
        params,
        train_set,
        num_boost_round=num_boost_round,
        valid_sets=[train_set],
        valid_names=["train"],
        callbacks=[lgb.log_evaluation(period=0)],
    )
    if list(booster.feature_name()) != list(features):
        raise RuntimeError(f"feature order drifted: {list(booster.feature_name())}")
    return FittedModel(
        booster=booster,
        weight_median=float(stats["weight_median"]),
        market_median=float(stats["market_median"]),
        features=list(features),
        best_iteration=int(num_boost_round),
        target="log",
    )


def apply_regime(frame: pd.DataFrame, model: FittedModel) -> np.ndarray:
    """Quote-following days use distance * quote. Every other day uses the booster."""
    pred = model.predict(frame)
    following = frame["quote_following"].to_numpy(dtype=bool)
    if following.any():
        if frame.loc[following, "quote_signal"].isna().any():
            raise ValueError("quote-following rows are missing quote_signal")
        baseline = quote_baseline(frame)
        pred = np.asarray(pred, dtype=float).copy()
        pred[following] = baseline[following]
    return pred
