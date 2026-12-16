"""Rolling-origin comparison for the freight-rate models.

Each fold trains only on days before the test month and stops on the last
21 days of that history. Metrics are always in dollars. The test month is
never used to pick trees, ridge alpha, or blend weights.

Folds are April through October 2025. April is a cold start: every earlier
day is quote-following, so no model has seen the other regime yet. November
and December look like the later non-quote months, so the mean over May,
July, August, and October is the number that decides whether to replace
the submission. The original blocked August protocol (train April–May,
stop on July, test August) is reported beside the rolling folds.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb

from src.features import (
    MODEL_FEATURES,
    add_past_lane_rates,
    attach_day_features,
    daily_quote_correlation,
    design_matrix,
    fit_medians,
    json_ready,
    load_loads,
    quote_baseline,
    regime_threshold,
    repo_root,
    stable_regime_threshold,
    write_json,
)
from src.model import LGB_PARAMS, fit_model, regression_metrics

HOLIDAYS = np.array(
    ["2025-01-01", "2025-11-27", "2025-12-25", "2026-01-01"],
    dtype="datetime64[D]",
)
TEST_MONTHS = [
    "2025-04",
    "2025-05",
    "2025-06",
    "2025-07",
    "2025-08",
    "2025-09",
    "2025-10",
]
NONQUOTE_MONTHS = {"2025-04", "2025-05", "2025-07", "2025-08", "2025-10"}
QUOTE_MONTHS = {"2025-06", "2025-09"}
# November has already seen April, so the cold-start April fold is not the
# deployment comparison.
DECISION_MONTHS = ["2025-05", "2025-07", "2025-08", "2025-10"]
RPM_LO = 1.0
RPM_HI = 4.0
ES_DAYS = 21


class DollarMAE(object):
    """CatBoost eval metric: MAE after exp, so early stopping is in dollars."""

    def is_max_optimal(self):
        return False

    def evaluate(self, approxes, target, weight):
        pred = np.exp(np.asarray(approxes[0], dtype=float))
        actual = np.exp(np.asarray(target, dtype=float))
        err = np.abs(pred - actual)
        if weight is None:
            return float(err.sum()), float(err.size)
        w = np.asarray(weight, dtype=float)
        return float(np.sum(err * w)), float(np.sum(w))

    def get_final_error(self, error, weight):
        return error


def _month_start(month: str) -> pd.Timestamp:
    return pd.Timestamp(month + "-01")


def _outlier_mask(frame: pd.DataFrame) -> np.ndarray:
    rpm = frame["posted_rate"].to_numpy(dtype=float) / frame["distance"].to_numpy(dtype=float)
    return (rpm < RPM_LO) | (rpm > RPM_HI)


def _slice_metrics(y, pred, mask: np.ndarray) -> dict:
    if mask.sum() == 0:
        return None
    return regression_metrics(y[mask], pred[mask])


def _pack(y, pred, outlier: np.ndarray) -> dict:
    pred = np.asarray(pred, dtype=float)
    return {
        "all": regression_metrics(y, pred),
        "outlier": _slice_metrics(y, pred, outlier),
        "inlier": _slice_metrics(y, pred, ~outlier),
    }


def _with_history(history: pd.DataFrame, query: pd.DataFrame) -> pd.DataFrame:
    """Lane and origin rate-per-mile from strictly earlier days."""
    return add_past_lane_rates(history, query)


def _near_holiday(dates: pd.Series) -> np.ndarray:
    values = pd.to_datetime(dates).to_numpy(dtype="datetime64[D]")
    delta = np.abs(values[:, None] - HOLIDAYS[None, :]).astype("timedelta64[D]").astype(int)
    return (delta.min(axis=1) <= 1).astype(np.int64)


def _matrix(frame: pd.DataFrame, medians: dict, extra: list[str] | None = None) -> pd.DataFrame:
    base = design_matrix(frame, MODEL_FEATURES, medians["weight_median"], medians["market_median"])
    for column in extra or []:
        if column == "near_holiday":
            base[column] = _near_holiday(frame["date"])
        elif column == "qcorr":
            base[column] = frame["qcorr"].to_numpy(dtype=float)
        else:
            base[column] = frame[column].to_numpy(dtype=float)
    numeric = [c for c in base.columns if c != "equipment"]
    if base[numeric].isna().any().any():
        base[numeric] = base[numeric].fillna(base[numeric].median(numeric_only=True)).fillna(0.0)
    return base


def _constraints(columns: list[str], on_weight: bool) -> list[int]:
    limits = []
    for name in columns:
        if name in {"distance", "log_distance"}:
            limits.append(1)
        elif on_weight and name == "weight_abs":
            limits.append(1)
        else:
            limits.append(0)
    return limits


def _dollar_feval(actual_dollars: np.ndarray, inverse):
    def feval(preds, dataset):
        pred = inverse(np.asarray(preds, dtype=float))
        mae = float(np.mean(np.abs(actual_dollars - pred)))
        return "dollar_mae", mae, False

    return feval


def _fit_lgb(
    fit_df,
    es_df,
    test_df,
    *,
    label_fn,
    inverse_fn,
    extra=None,
    objective="regression_l1",
    alpha=None,
    monotone=None,
    weights=None,
    dollar_early_stop=True,
):
    medians = fit_medians(fit_df)
    x_fit = _matrix(fit_df, medians, extra)
    x_es = _matrix(es_df, medians, extra)
    x_test = _matrix(test_df, medians, extra)
    y_fit = label_fn(fit_df)
    y_es = label_fn(es_df)
    params = dict(LGB_PARAMS)
    params["objective"] = objective
    params["metric"] = "None" if dollar_early_stop else objective
    if alpha is not None:
        params["alpha"] = alpha
    if monotone is not None:
        params["monotone_constraints"] = _constraints(list(x_fit.columns), monotone == "weight")
        if monotone == "distance":
            params["monotone_constraints"] = _constraints(list(x_fit.columns), False)
    train_set = lgb.Dataset(
        x_fit,
        label=y_fit,
        weight=weights,
        categorical_feature=["equipment"],
        free_raw_data=False,
    )
    valid_set = lgb.Dataset(
        x_es,
        label=y_es,
        categorical_feature=["equipment"],
        reference=train_set,
        free_raw_data=False,
    )
    inverse_es = inverse_fn(es_df)
    callbacks = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)]
    fit_kwargs = {}
    if dollar_early_stop:
        fit_kwargs["feval"] = _dollar_feval(es_df["posted_rate"].to_numpy(dtype=float), inverse_es)
    booster = lgb.train(
        params,
        train_set,
        num_boost_round=2000,
        valid_sets=[valid_set],
        valid_names=["es"],
        callbacks=callbacks,
        **fit_kwargs,
    )
    iteration = int(booster.best_iteration or booster.num_trees())
    raw = booster.predict(x_test, num_iteration=iteration)
    return inverse_fn(test_df)(raw), iteration


def _label_rate(frame):
    return frame["posted_rate"].to_numpy(dtype=float)


def _label_log(frame):
    return np.log(frame["posted_rate"].to_numpy(dtype=float))


def _label_resid(frame):
    return np.log(frame["posted_rate"].to_numpy(dtype=float) / quote_baseline(frame))


def _inv_identity(_frame):
    return lambda pred: pred


def _inv_exp(_frame):
    return lambda pred: np.exp(pred)


def _inv_resid(frame):
    scale = quote_baseline(frame)

    def inverse(pred):
        return np.exp(pred) * scale

    return inverse


def _fit_ridge(fit_df, es_df, test_df):
    medians = fit_medians(fit_df)

    def parts(frame):
        matrix = _matrix(frame, medians)
        numeric = matrix.drop(columns=["equipment"]).astype(float)
        dummies = pd.get_dummies(matrix["equipment"].astype(str), prefix="eq")
        return numeric, dummies

    x_fit, d_fit = parts(fit_df)
    x_es, d_es = parts(es_df)
    x_test, d_test = parts(test_df)
    columns = sorted(set(d_fit.columns) | set(d_es.columns) | set(d_test.columns))
    d_fit = d_fit.reindex(columns=columns, fill_value=0)
    d_es = d_es.reindex(columns=columns, fill_value=0)
    d_test = d_test.reindex(columns=columns, fill_value=0)
    scaler = StandardScaler()
    z_fit = np.hstack([scaler.fit_transform(x_fit), d_fit.to_numpy(dtype=float)])
    z_es = np.hstack([scaler.transform(x_es), d_es.to_numpy(dtype=float)])
    z_test = np.hstack([scaler.transform(x_test), d_test.to_numpy(dtype=float)])
    y_fit = _label_log(fit_df)
    y_es_dollars = es_df["posted_rate"].to_numpy(dtype=float)
    best_alpha, best_mae = None, None
    for alpha in (0.3, 1.0, 3.0, 10.0, 30.0):
        model = Ridge(alpha=alpha)
        model.fit(z_fit, y_fit)
        pred = np.exp(model.predict(z_es))
        mae = float(np.mean(np.abs(y_es_dollars - pred)))
        if best_mae is None or mae < best_mae:
            best_alpha, best_mae = alpha, mae
    model = Ridge(alpha=best_alpha)
    model.fit(z_fit, y_fit)
    return np.exp(model.predict(z_test)), best_alpha


def _fit_catboost(fit_df, es_df, test_df):
    medians = fit_medians(fit_df)

    def pool(frame, label):
        matrix = _matrix(frame, medians)
        matrix["equipment"] = matrix["equipment"].astype(str)
        return Pool(matrix, label=label, cat_features=["equipment"])

    model = CatBoostRegressor(
        loss_function="MAE",
        eval_metric=DollarMAE(),
        learning_rate=0.05,
        depth=6,
        iterations=2000,
        random_seed=42,
        thread_count=4,
        od_type="Iter",
        od_wait=50,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(
        pool(fit_df, _label_log(fit_df)),
        eval_set=pool(es_df, _label_log(es_df)),
        use_best_model=True,
    )
    pred = np.exp(model.predict(pool(test_df, None)))
    return pred, int(model.get_best_iteration() or model.tree_count_)


def _recency_weights(dates: pd.Series, ref: pd.Timestamp, half_life: float) -> np.ndarray:
    age = (ref - pd.to_datetime(dates)).dt.days.clip(lower=0).to_numpy(dtype=float)
    return np.exp(-np.log(2.0) * age / half_life)


def _nonquote_fit_es(history: pd.DataFrame):
    """Early-stop on the latest non-quote days, not the latest calendar days.

    June and September are quote-following, so the 21 days before July or
    October contain no non-quote rows. Using those days as the stopping set
    dropped the tree and left the product rule in its place.
    """
    nonquote = history.loc[~history["quote_following"]].copy()
    dates = sorted(pd.to_datetime(nonquote["date"]).unique())
    if len(dates) < 28:
        empty = nonquote.iloc[0:0].copy()
        return empty, empty
    es_dates = set(dates[-ES_DAYS:])
    es = nonquote.loc[pd.to_datetime(nonquote["date"]).isin(es_dates)].copy()
    fit = nonquote.loc[~pd.to_datetime(nonquote["date"]).isin(es_dates)].copy()
    return fit, es


def _fold_frames(labeled: pd.DataFrame, month: str):
    start = _month_start(month)
    history = labeled.loc[labeled["date"] < start].copy()
    test = labeled.loc[labeled["date"].dt.strftime("%Y-%m") == month].copy()
    es_start = start - pd.Timedelta(days=ES_DAYS)
    es = history.loc[history["date"] >= es_start].copy()
    fit = history.loc[history["date"] < es_start].copy()
    return fit, es, test, history


def _attach_regime(fit, es, test, history):
    daily = daily_quote_correlation(history)
    info = stable_regime_threshold(daily)
    threshold = info["threshold"]
    daily_test = daily_quote_correlation(test)
    history = attach_day_features(history, daily, threshold)
    fit = attach_day_features(fit, daily, threshold)
    es = attach_day_features(es, daily, threshold)
    test = attach_day_features(test, daily_test, threshold)
    return fit, es, test, history, info


def _check_past_means():
    history = pd.DataFrame({
        "date": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-02"]),
        "pickup": ["A", "A", "A"],
        "delivery": ["B", "B", "B"],
        "posted_rate": [100.0, 300.0, 400.0],
        "distance": [100.0, 100.0, 100.0],
    })
    query = history.iloc[[2]].copy()
    scored = add_past_lane_rates(history, query)
    if not np.isclose(scored["lane_rpm"].iloc[0], 2.0) or scored["lane_n"].iloc[0] != 2:
        raise RuntimeError(f"past-mean leakage check failed: {scored[['lane_rpm', 'lane_n']].iloc[0].to_dict()}")
    # The row's own day is not in its history, even when history and query are the same frame.
    same = add_past_lane_rates(history, history)
    if np.isfinite(same["lane_rpm"].iloc[0]):
        raise RuntimeError("same-day lane history leaked into the first day")


def _continuity(labeled: pd.DataFrame) -> dict:
    """The original blocked August protocol, so this run can be compared with $102.62."""
    daily = daily_quote_correlation(labeled)
    info = regime_threshold(daily)
    frame = attach_day_features(labeled, daily, info["threshold"])
    nonclean = frame.loc[~frame["quote_following"]].copy()
    train = nonclean.loc[nonclean["date"] < "2025-07-01"].copy()
    valid = nonclean.loc[(nonclean["date"] >= "2025-07-01") & (nonclean["date"] < "2025-08-01")].copy()
    august = frame.loc[(frame["date"] >= "2025-08-01") & (frame["date"] < "2025-09-01")].copy()
    model = fit_model(train, MODEL_FEATURES, valid_df=valid)
    pred = model.predict(august)
    metrics = regression_metrics(august["posted_rate"], pred)
    outlier = _outlier_mask(august)
    return {
        "protocol": "train non-quote April-May, early stop July, test August, raw-dollar MAE",
        "trees": model.best_iteration,
        "metrics": _pack(august["posted_rate"].to_numpy(dtype=float), pred, outlier),
    }


def _outlier_auc(fit_df, test_df) -> dict | None:
    y_fit = _outlier_mask(fit_df).astype(int)
    y_test = _outlier_mask(test_df).astype(int)
    if y_fit.sum() < 15 or y_test.sum() < 5 or y_test.sum() == len(y_test):
        return None
    medians = fit_medians(fit_df)
    x_fit = _matrix(fit_df, medians)
    x_test = _matrix(test_df, medians)
    x_fit["equipment"] = x_fit["equipment"].cat.codes
    x_test["equipment"] = x_test["equipment"].cat.codes
    pos = max(int(y_fit.sum()), 1)
    params = dict(LGB_PARAMS)
    params.update({
        "objective": "binary",
        "metric": "auc",
        "scale_pos_weight": float((len(y_fit) - pos) / pos),
    })
    booster = lgb.train(
        params,
        lgb.Dataset(x_fit, label=y_fit, free_raw_data=False),
        num_boost_round=200,
        callbacks=[lgb.log_evaluation(0)],
    )
    proba = booster.predict(x_test)
    return {
        "auc": float(roc_auc_score(y_test, proba)),
        "average_precision": float(average_precision_score(y_test, proba)),
        "n_test_outliers": int(y_test.sum()),
        "base_rate": float(y_test.mean()),
    }


def _adversarial(train: pd.DataFrame, validation: pd.DataFrame) -> dict:
    daily_train = daily_quote_correlation(train)
    daily_val = daily_quote_correlation(validation)
    train = attach_day_features(train, daily_train, 0.0)
    validation = attach_day_features(validation, daily_val, 0.0)
    medians = fit_medians(train)
    extra = ["qcorr", "quote_signal"]
    x_train = _matrix(train, medians, extra)
    x_val = _matrix(validation, medians, extra)
    x_train["equipment"] = x_train["equipment"].astype(str)
    x_val["equipment"] = x_val["equipment"].astype(str)
    combined = pd.concat([x_train, x_val], ignore_index=True)
    labels = np.array([0] * len(x_train) + [1] * len(x_val))
    dummies = pd.get_dummies(combined["equipment"], prefix="eq")
    numeric_cols = [c for c in combined.columns if c != "equipment"]
    numeric = combined[numeric_cols].astype(float)
    features = np.hstack([numeric.to_numpy(dtype=float), dummies.to_numpy(dtype=float)])
    names = numeric_cols + list(dummies.columns)
    aucs = []
    coefs = np.zeros(features.shape[1])
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train_idx, test_idx in splitter.split(features, labels):
        scaler = StandardScaler()
        z_train = scaler.fit_transform(features[train_idx])
        z_test = scaler.transform(features[test_idx])
        clf = LogisticRegression(max_iter=500)
        clf.fit(z_train, labels[train_idx])
        proba = clf.predict_proba(z_test)[:, 1]
        aucs.append(float(roc_auc_score(labels[test_idx], proba)))
        coefs += np.abs(clf.coef_[0])
    coefs /= 5.0
    order = np.argsort(-coefs)
    shifts = []
    for column in ("distance", "weight_abs", "market_filled", "quote_signal", "qcorr", "pickup_lat", "delivery_lat"):
        shifts.append({
            "feature": column,
            "train_mean": float(x_train[column].astype(float).mean()),
            "validation_mean": float(x_val[column].astype(float).mean()),
        })
    return {
        "model": "L2 logistic regression, 5-fold stratified CV, features only, no posted_rate and no calendar month",
        "auc_mean": float(np.mean(aucs)),
        "auc_std": float(np.std(aucs, ddof=1)),
        "auc_folds": aucs,
        "top_features": [
            {"feature": names[int(i)], "mean_abs_coefficient": float(coefs[int(i)])}
            for i in order[:12]
        ],
        "mean_shifts": shifts,
    }


def _quantiles(fit_df, es_df, test_df) -> dict:
    low, _ = _fit_lgb(
        fit_df, es_df, test_df,
        label_fn=_label_log, inverse_fn=_inv_exp,
        objective="quantile", alpha=0.1, dollar_early_stop=False,
    )
    high, _ = _fit_lgb(
        fit_df, es_df, test_df,
        label_fn=_label_log, inverse_fn=_inv_exp,
        objective="quantile", alpha=0.9, dollar_early_stop=False,
    )
    y = test_df["posted_rate"].to_numpy(dtype=float)
    # Keep the interval oriented even if a tree crosses.
    lo = np.minimum(low, high)
    hi = np.maximum(low, high)
    cover = (y >= lo) & (y <= hi)
    width = hi - lo
    return {
        "coverage": float(cover.mean()),
        "mean_width": float(width.mean()),
        "median_width": float(np.median(width)),
        "mean_width_over_rate": float(np.mean(width / y)),
    }


def _mean_std(rows: list[dict], key: str) -> dict:
    values = [row[key] for row in rows if row.get(key) is not None]
    if not values:
        return {"mean": None, "std": None, "n_folds": 0}
    arr = np.array([row[key] for row in values], dtype=float) if False else np.array(
        [v["mae"] if isinstance(v, dict) else v for v in values], dtype=float
    )
    # key path handled below
    return {}


def _mae_of(pack, subset):
    block = pack.get(subset) if isinstance(pack, dict) else None
    if not block:
        return None
    return block["mae"]


def _summarize(model_rows: list[dict]) -> dict:
    def stats(months, subset):
        vals = []
        for row in model_rows:
            if row["month"] not in months:
                continue
            value = _mae_of(row["metrics"], subset)
            if value is not None:
                vals.append(value)
        if not vals:
            return {"mean": None, "std": None, "n_folds": 0}
        arr = np.array(vals, dtype=float)
        return {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "n_folds": int(arr.size),
        }

    all_months = [row["month"] for row in model_rows]
    return {
        "all_folds": {subset: stats(all_months, subset) for subset in ("all", "outlier", "inlier")},
        "decision_nonquote_may_onward": {
            subset: stats(DECISION_MONTHS, subset) for subset in ("all", "outlier", "inlier")
        },
        "nonquote_folds": {subset: stats(sorted(NONQUOTE_MONTHS), subset) for subset in ("all", "outlier", "inlier")},
        "quote_folds": {subset: stats(sorted(QUOTE_MONTHS), subset) for subset in ("all", "outlier", "inlier")},
        "august": next(row for row in model_rows if row["month"] == "2025-08")["metrics"],
    }


def _worst_misses(frame: pd.DataFrame, pred: np.ndarray, limit: int = 50) -> list[dict]:
    view = frame.copy()
    view["predicted"] = pred
    view["rpm"] = view["posted_rate"] / view["distance"]
    view["ae"] = np.abs(view["posted_rate"] - view["predicted"])
    view["day_equip_rpm"] = view.groupby(["date", "equipment"])["rpm"].transform("median")
    view["rpm_vs_day"] = view["rpm"] / view["day_equip_rpm"]
    view = view.sort_values("ae", ascending=False).head(limit)
    rows = []
    for _, row in view.iterrows():
        if row["rpm"] < RPM_LO or row["rpm"] > RPM_HI:
            kind = "data error: rate per mile outside $1-$4, far from that day's equipment median"
        elif row["rpm_vs_day"] < 0.6 or row["rpm_vs_day"] > 1.7:
            kind = "data error: rate per mile disagrees with the same day's same equipment"
        elif bool(row.get("quote_following")) and abs(row["posted_rate"] / (row["distance"] * row["quote_signal"]) - 1) > 0.15:
            kind = "label left the quote on a quote-following day"
        else:
            kind = "genuine miss: rate per mile sits with that day's book"
        rows.append({
            "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
            "pickup": row["pickup"],
            "delivery": row["delivery"],
            "equipment": row["equipment"],
            "distance": round(float(row["distance"]), 1),
            "weight": None if pd.isna(row["weight"]) else round(float(row["weight"]), 1),
            "market_index": None if pd.isna(row["market_index"]) else round(float(row["market_index"]), 3),
            "quote_signal": round(float(row["quote_signal"]), 3),
            "posted_rate": round(float(row["posted_rate"]), 2),
            "predicted": round(float(row["predicted"]), 2),
            "ae": round(float(row["ae"]), 2),
            "rpm": round(float(row["rpm"]), 3),
            "day_equip_rpm": round(float(row["day_equip_rpm"]), 3),
            "kind": kind,
        })
    return rows


def main() -> None:
    _check_past_means()
    root = repo_root()
    labeled = load_loads(root / "data" / "train_test.csv")
    validation = load_loads(root / "data" / "validation.csv")
    labeled["rpm"] = labeled["posted_rate"] / labeled["distance"]
    print("Continuity check: original blocked August protocol...")
    continuity = _continuity(labeled)
    print(
        f"  MAE {continuity['metrics']['all']['mae']:.2f}  "
        f"trees {continuity['trees']}  "
        f"inlier {continuity['metrics']['inlier']['mae']:.2f}  "
        f"outlier {continuity['metrics']['outlier']['mae']:.2f} "
        f"n_out {continuity['metrics']['outlier']['n']}"
    )

    rpm = labeled["rpm"]
    outlier = (rpm < RPM_LO) | (rpm > RPM_HI)
    outlier_profile = {
        "rule": "posted_rate / distance < $1 or > $4",
        "n": int(outlier.sum()),
        "share": float(outlier.mean()),
        "n_low": int((rpm < RPM_LO).sum()),
        "n_high": int((rpm > RPM_HI).sum()),
        "by_month": {
            month: {
                "n": int(sub.sum()),
                "share": float(sub.mean()),
            }
            for month, sub in outlier.groupby(labeled["date"].dt.strftime("%Y-%m"))
        },
        "rpm_p01": float(rpm.quantile(0.01)),
        "rpm_p50": float(rpm.quantile(0.50)),
        "rpm_p99": float(rpm.quantile(0.99)),
        "rpm_min": float(rpm.min()),
        "rpm_max": float(rpm.max()),
    }

    results = {}
    oof = []
    auc_rows = []
    quantile_rows = []
    specs_note = []

    for month in TEST_MONTHS:
        fit, es, test, history = _fold_frames(labeled, month)
        fit, es, test, history, regime = _attach_regime(fit, es, test, history)
        # History features may use labels from the fit and early-stopping rows,
        # and nothing from the test month. Same-day rows are excluded inside the lookup.
        fit_h = _with_history(history, fit)
        es_h = _with_history(history, es)
        test_h = _with_history(history, test)
        y = test["posted_rate"].to_numpy(dtype=float)
        out_mask = _outlier_mask(test)
        ref = _month_start(month) - pd.Timedelta(days=1)
        print(f"\n=== {month}  fit {len(fit):,}  es {len(es):,}  test {len(test):,}  outliers {int(out_mask.sum())} ===")

        preds = {}
        trees = {}

        preds["quote_product"] = quote_baseline(test)
        trees["quote_product"] = None

        nonquote_fit, nonquote_es = _nonquote_fit_es(history)
        nonquote_fit = _with_history(history, nonquote_fit)
        nonquote_es = _with_history(history, nonquote_es)
        print(
            f"  threshold {regime['threshold']:.3f} ({regime['rule']}, widest-gap {regime['widest_gap_threshold']:.3f})  "
            f"test quote-following days {int(test.groupby('date')['quote_following'].first().sum())}"
            f"/{test['date'].nunique()}  nonquote fit {len(nonquote_fit):,} es {len(nonquote_es):,}"
        )
        if len(nonquote_fit) >= 300 and len(nonquote_es) >= 50:
            tree_pred, n_trees = _fit_lgb(
                nonquote_fit, nonquote_es, test_h,
                label_fn=_label_rate, inverse_fn=_inv_identity,
            )
            switched = tree_pred.copy()
            follow = test_h["quote_following"].to_numpy(dtype=bool)
            switched[follow] = quote_baseline(test_h)[follow]
            preds["regime_switch"] = switched
            trees["regime_switch"] = n_trees
        else:
            preds["regime_switch"] = quote_baseline(test)
            trees["regime_switch"] = 0

        model_calls = [
            ("lgb_l1_raw", dict(label_fn=_label_rate, inverse_fn=_inv_identity)),
            ("lgb_mae_log", dict(label_fn=_label_log, inverse_fn=_inv_exp)),
            ("lgb_huber_log", dict(label_fn=_label_log, inverse_fn=_inv_exp, objective="huber", alpha=0.2)),
            ("lgb_mae_log_resid", dict(label_fn=_label_resid, inverse_fn=_inv_resid, extra=["qcorr"])),
            # regression_l1 rejects monotone_constraints, so the constraint test uses
            # L2 on the log target and early-stops on dollar MAE. The unconstrained
            # L2 model is the control.
            ("lgb_l2_log", dict(label_fn=_label_log, inverse_fn=_inv_exp, objective="regression")),
            ("lgb_l2_log_monotone_distance", dict(
                label_fn=_label_log, inverse_fn=_inv_exp, objective="regression", monotone="distance",
            )),
            ("lgb_l2_log_monotone_distance_weight", dict(
                label_fn=_label_log, inverse_fn=_inv_exp, objective="regression", monotone="weight",
            )),
            ("lgb_log_lane", dict(
                label_fn=_label_log, inverse_fn=_inv_exp,
                extra=["lane_rpm", "lane_n", "origin_rpm", "origin_n"],
            )),
            ("lgb_log_lane_recency90", dict(
                label_fn=_label_log, inverse_fn=_inv_exp,
                extra=["lane_rpm", "lane_n", "origin_rpm", "origin_n"],
                weights=_recency_weights(fit_h["date"], ref, 90),
            )),
            ("lgb_log_recency90", dict(
                label_fn=_label_log, inverse_fn=_inv_exp,
                weights=_recency_weights(fit_h["date"], ref, 90),
            )),
            ("lgb_log_holiday", dict(label_fn=_label_log, inverse_fn=_inv_exp, extra=["near_holiday"])),
            ("lgb_mae_log_nonquote", None),
            ("lgb_log_lane_nonquote", None),
        ]
        for name, kwargs in model_calls:
            if name in {"lgb_mae_log_nonquote", "lgb_log_lane_nonquote"}:
                if len(nonquote_fit) < 300 or len(nonquote_es) < 50:
                    continue
                extra = ["lane_rpm", "lane_n", "origin_rpm", "origin_n"] if name.endswith("nonquote") and "lane" in name else None
                pred, n_trees = _fit_lgb(
                    nonquote_fit, nonquote_es, test_h,
                    label_fn=_label_log, inverse_fn=_inv_exp, extra=extra,
                )
            else:
                pred, n_trees = _fit_lgb(fit_h, es_h, test_h, **kwargs)
            preds[name] = pred
            trees[name] = n_trees
        if "lgb_log_lane_nonquote" in preds:
            follow = test_h["quote_following"].to_numpy(dtype=bool)
            switched = preds["lgb_log_lane_nonquote"].copy()
            switched[follow] = quote_baseline(test_h)[follow]
            preds["regime_lane"] = switched
            trees["regime_lane"] = trees["lgb_log_lane_nonquote"]
        # Product on days inside the negative quote cluster, lane model otherwise.
        # The lane model is trained on every past row. Quote months stay in the
        # fit so the tree sees both regimes; the switch is applied only at prediction.
        follow = test_h["quote_following"].to_numpy(dtype=bool)
        switched = preds["lgb_log_lane"].copy()
        switched[follow] = quote_baseline(test_h)[follow]
        preds["regime_lane_all"] = switched
        trees["regime_lane_all"] = trees["lgb_log_lane"]

        ridge_pred, ridge_alpha = _fit_ridge(fit_h, es_h, test_h)
        preds["ridge_log"] = ridge_pred
        trees["ridge_log"] = ridge_alpha
        cat_pred, cat_trees = _fit_catboost(fit_h, es_h, test_h)
        preds["catboost_log"] = cat_pred
        trees["catboost_log"] = cat_trees
        preds["ensemble_log"] = (preds["lgb_mae_log"] + preds["catboost_log"] + preds["ridge_log"]) / 3.0
        trees["ensemble_log"] = None

        for name, pred in preds.items():
            packed = _pack(y, pred, out_mask)
            results.setdefault(name, []).append({
                "month": month,
                "n": int(len(test)),
                "n_outlier": int(out_mask.sum()),
                "trees_or_alpha": trees.get(name),
                "regime_threshold": regime["threshold"],
                "regime_rule": regime.get("rule"),
                "widest_gap_threshold": regime.get("widest_gap_threshold"),
                "metrics": packed,
            })
            print(
                f"  {name:32s} MAE {packed['all']['mae']:7.2f}  "
                f"in {packed['inlier']['mae']:7.2f}  out {packed['outlier']['mae']:8.2f}"
            )

        kept = test_h.copy()
        kept["pred_regime"] = preds["regime_switch"]
        kept["pred_log"] = preds["lgb_mae_log"]
        kept["pred_resid"] = preds["lgb_mae_log_resid"]
        kept["pred_ensemble"] = preds["ensemble_log"]
        kept["pred_lane"] = preds["lgb_log_lane"]
        oof.append(kept)

        auc = _outlier_auc(pd.concat([fit, es], ignore_index=True), test)
        if auc is not None:
            auc["month"] = month
            auc_rows.append(auc)
            print(f"  outlier AUC {auc['auc']:.3f}  AP {auc['average_precision']:.3f}")

        qrow = _quantiles(fit_h, es_h, test_h)
        qrow["month"] = month
        quantile_rows.append(qrow)
        print(f"  P10-P90 coverage {qrow['coverage']:.3f}  mean width ${qrow['mean_width']:.0f}")

    print("\nAdversarial validation...")
    adversarial = _adversarial(labeled, validation)
    print(f"  AUC {adversarial['auc_mean']:.3f} ± {adversarial['auc_std']:.3f}")

    summaries = {name: _summarize(rows) for name, rows in results.items()}
    oof_frame = pd.concat(oof, ignore_index=True)
    # Worst misses of the log model on the decision months, where a replacement would be judged.
    decision = oof_frame.loc[oof_frame["date"].dt.strftime("%Y-%m").isin(DECISION_MONTHS)].copy()
    misses = _worst_misses(decision, decision["pred_lane"].to_numpy(dtype=float))
    inlier_decision = decision.loc[
        (decision["posted_rate"] / decision["distance"] >= RPM_LO)
        & (decision["posted_rate"] / decision["distance"] <= RPM_HI)
    ].copy()
    genuine = _worst_misses(inlier_decision, inlier_decision["pred_lane"].to_numpy(dtype=float), limit=20)
    kind_counts = {}
    for row in misses:
        kind_counts[row["kind"]] = kind_counts.get(row["kind"], 0) + 1

    auc_values = [row["auc"] for row in auc_rows]
    outlier_auc = {
        "label": "rpm < $1 or rpm > $4, features of the current model only, no lane-history rates",
        "folds": auc_rows,
        "mean": float(np.mean(auc_values)) if auc_values else None,
        "std": float(np.std(auc_values, ddof=1)) if len(auc_values) > 1 else None,
        "hybrid": "skipped" if (not auc_values or float(np.mean(auc_values)) < 0.70) else "eligible",
    }

    payload = {
        "outlier_definition": outlier_profile,
        "continuity_blocked_august": continuity,
        "folds": {name: rows for name, rows in results.items()},
        "summary": summaries,
        "outlier_classifier": outlier_auc,
        "adversarial": adversarial,
        "quantile_log_rate": quantile_rows,
        "quantile_mean_coverage": float(np.mean([row["coverage"] for row in quantile_rows])),
        "worst_misses_lane_model_decision_months": misses,
        "worst_inlier_misses_lane_model": genuine,
        "worst_miss_kinds": kind_counts,
        "notes": specs_note,
    }
    write_json(root / "artifacts" / "rolling_cv.json", payload)
    pd.DataFrame(misses).to_csv(root / "artifacts" / "worst_misses.csv", index=False)

    print("\nDecision MAE (mean over May, Jul, Aug, Oct), all rows:")
    ranking = []
    for name, summary in summaries.items():
        block = summary["decision_nonquote_may_onward"]["all"]
        ranking.append((block["mean"], name, block["std"], summary["quote_folds"]["all"]["mean"]))
    for mean, name, std, quote_mean in sorted(ranking):
        print(f"  {name:32s} {mean:7.2f} ± {std:5.2f}   quote-fold mean {quote_mean}")
    print(f"Outlier classifier mean AUC {outlier_auc['mean']}")
    print(f"Wrote artifacts/rolling_cv.json")


if __name__ == "__main__":
    main()
