"""Fit the rolling-CV winner and leave the original submission files alone.

The winner is a switch. On a quote-following day the prediction is
distance times quote_signal. On every other day it is LightGBM, absolute
error on log(posted_rate), with past lane and origin rate-per-mile.
Those history features use only earlier days.

Tree count is the average of the May and August fold iterations. Those two
decision folds stop on a non-quote month (April and July). July and October
stop on June and September, which are quote-following, so their iteration
counts chase a rule the switch will not use in November.

This script writes models/rate_model_v2.txt and models/model_meta_v2.json.
It does not rewrite models/rate_model.txt, validation_predictions.csv, or
data/december_chart_inputs.csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.features import (
    LANE_FEATURES,
    MODEL_FEATURES,
    add_past_lane_rates,
    build_city_coordinates,
    daily_quote_correlation,
    load_loads,
    repo_root,
    stable_regime_threshold,
    write_json,
)
from src.model import fit_fixed_log_model, regression_metrics
from src.rolling_cv import _check_past_means, _fit_lgb, _fold_frames, _inv_exp, _label_log, _with_history

V2_FEATURES = MODEL_FEATURES + LANE_FEATURES
# Decision folds whose 21-day stopping window is itself a non-quote month.
STOP_MONTHS = ("2025-05", "2025-08")


def _tree_count(payload: dict) -> tuple[int, dict]:
    found = {}
    for row in payload["folds"]["lgb_log_lane"]:
        if row["month"] in STOP_MONTHS:
            found[row["month"]] = int(row["trees_or_alpha"])
    missing = [month for month in STOP_MONTHS if month not in found]
    if missing:
        raise RuntimeError(f"rolling CV is missing lane iterations for {missing}")
    chosen = int(round(sum(found[month] for month in STOP_MONTHS) / len(STOP_MONTHS)))
    return chosen, found


def _fill_lane(frame):
    filled = frame.copy()
    fills = {}
    for column in LANE_FEATURES:
        if not filled[column].isna().any():
            fills[column] = None
            continue
        if column.endswith("_n"):
            value = 0.0
        else:
            value = float(filled[column].median())
            if not np.isfinite(value):
                value = 0.0
        filled[column] = filled[column].fillna(value)
        fills[column] = value
    return filled, fills


def _check_august(labeled, expected_mae: float) -> dict:
    fit, es, test, history = _fold_frames(labeled, "2025-08")
    fit = _with_history(history, fit)
    es = _with_history(history, es)
    test = _with_history(history, test)
    pred, trees = _fit_lgb(
        fit,
        es,
        test,
        label_fn=_label_log,
        inverse_fn=_inv_exp,
        extra=list(LANE_FEATURES),
    )
    metrics = regression_metrics(test["posted_rate"], pred)
    if abs(metrics["mae"] - expected_mae) > 0.05:
        raise RuntimeError(
            f"August lane reproduction MAE {metrics['mae']:.4f} "
            f"does not match the saved rolling CV {expected_mae:.4f}"
        )
    print(
        f"August lane reproduction MAE {metrics['mae']:.2f} "
        f"matches the rolling CV ({trees} trees)."
    )
    return {"mae": metrics["mae"], "trees": int(trees), "expected_mae": expected_mae}


def main() -> dict:
    _check_past_means()
    root = repo_root()
    payload = json.loads((root / "artifacts" / "rolling_cv.json").read_text())
    labeled = load_loads(root / "data" / "train_test.csv")
    expected = float(payload["summary"]["regime_lane_all"]["august"]["all"]["mae"])
    check = _check_august(labeled, expected)

    daily = daily_quote_correlation(labeled)
    regime = stable_regime_threshold(daily)
    trees, fold_trees = _tree_count(payload)
    featured = add_past_lane_rates(labeled, labeled)
    featured, fills = _fill_lane(featured)
    print(f"Fitting the final log-lane model on {len(featured):,} rows for {trees} trees...")
    model = fit_fixed_log_model(featured, V2_FEATURES, trees)
    city_map, conflicts = build_city_coordinates(labeled)

    model_path = root / "models" / "rate_model_v2.txt"
    model.booster.save_model(str(model_path))
    meta = {
        "features": V2_FEATURES,
        "target": "log",
        "weight_median": model.weight_median,
        "market_median": model.market_median,
        "regime_threshold": regime["threshold"],
        "regime_rule": regime["rule"],
        "negative_cluster_max": regime.get("negative_cluster_max"),
        "widest_gap_threshold": regime.get("widest_gap_threshold"),
        "lane_fills": fills,
        "best_iteration": int(model.best_iteration),
        "trees_selected_on": (
            "Mean of the May and August lane-model iterations. "
            "Those folds stop on a non-quote month. July and October stop on "
            "quote-following months, so their counts are not used."
        ),
        "fold_iterations": fold_trees,
        "equipment_levels": ["Dry Van", "Flatbed", "Reefer"],
        "city_coordinates": city_map,
        "coordinate_conflicts": conflicts,
        "seed": 42,
        "objective": "regression_l1 on log(posted_rate)",
        "n_rows": int(len(featured)),
        "train_end": "2025-10-31",
        "august_reproduction": check,
        "decision_mae_mean": payload["summary"]["regime_lane_all"]["decision_nonquote_may_onward"]["all"]["mean"],
        "incumbent_decision_mae_mean": payload["summary"]["regime_switch"]["decision_nonquote_may_onward"]["all"]["mean"],
    }
    write_json(root / "models" / "model_meta_v2.json", meta)
    print(f"Wrote {model_path}")
    print(
        f"Threshold {regime['threshold']:.4f} ({regime['rule']}). "
        f"Widest-gap cut on the same days was {regime['widest_gap_threshold']:.4f}."
    )
    return meta


if __name__ == "__main__":
    main()
