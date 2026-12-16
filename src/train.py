"""Fit the freight-rate model and write the validation metrics.

The labeled file ends on 2025-10-31. The loads we have to score start on
2025-11-01. Nothing in the evaluation below is a random row split: every
test window is a later block of days than the rows the booster was fit on.

The switch between regimes is the day-level correlation of log(distance)
and quote_signal. That correlation does not use posted_rate. November and
December sit in the same cluster as August, not in the quote-following
cluster, so the number that matters for the submission is how the booster
does on August-like days.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.eda import build_eda
from src.features import (
    MODEL_FEATURES,
    NO_COORD_FEATURES,
    QUOTE_MODEL_FEATURES,
    attach_day_features,
    build_city_coordinates,
    daily_quote_correlation,
    load_loads,
    quote_baseline,
    regime_threshold,
    repo_root,
    write_json,
)
from src.model import (
    LGB_PARAMS,
    distance_band,
    fit_model,
    gain_table,
    regression_metrics,
    slice_metrics,
)
from src.plots import plot_regime


def _months(frame: pd.DataFrame) -> list:
    return sorted(frame["date"].dt.strftime("%Y-%m").unique().tolist())


def _between(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    return frame[(frame["date"] >= start_ts) & (frame["date"] < end_ts)].copy()


def _show(title: str, metrics: dict) -> None:
    print(
        f"{title:52s} n={metrics['n']:5d}  MAE={metrics['mae']:8.2f}  "
        f"MedAE={metrics['medae']:7.2f}  MAPE={metrics['mape']:.4f}  "
        f"RMSE={metrics['rmse']:8.2f}  R2={metrics['r2']:.3f}  "
        f"bias={metrics['bias_actual_minus_predicted']:7.2f}"
    )


def _record(name, purpose, frame, pred, train_frame, valid_frame, trees, features) -> dict:
    metrics = regression_metrics(frame["posted_rate"], pred)
    _show(name, metrics)
    return {
        "name": name,
        "purpose": purpose,
        "metrics": metrics,
        "n_train": None if train_frame is None else int(len(train_frame)),
        "n_early_stopping": None if valid_frame is None else int(len(valid_frame)),
        "train_months": None if train_frame is None else _months(train_frame),
        "early_stopping_months": None if valid_frame is None else _months(valid_frame),
        "test_months": _months(frame),
        "test_start": frame["date"].min(),
        "test_end": frame["date"].max(),
        "trees": None if trees is None else int(trees),
        "features": features,
    }


def _qcorr_by_month(daily: pd.Series) -> dict:
    frame = daily.rename("qcorr").to_frame()
    out = {}
    for month, sub in frame.groupby(frame.index.to_period("M")):
        out[str(month)] = {
            "min": float(sub["qcorr"].min()),
            "median": float(sub["qcorr"].median()),
            "max": float(sub["qcorr"].max()),
            "n_days": int(len(sub)),
        }
    return out


def main() -> dict:
    root = repo_root()
    train = load_loads(root / "data" / "train_test.csv")
    validation = load_loads(root / "data" / "validation.csv")
    print(f"Loaded {len(train):,} development rows and {len(validation):,} rows to score.")

    daily_train = daily_quote_correlation(train)
    daily_val = daily_quote_correlation(validation)
    threshold_info = regime_threshold(daily_train)
    threshold = threshold_info["threshold"]
    train = attach_day_features(train, daily_train, threshold)
    validation = attach_day_features(validation, daily_val, threshold)
    print(
        f"Regime threshold {threshold:.4f} "
        f"(gap {threshold_info['gap_low']:.3f} to {threshold_info['gap_high']:.3f})."
    )

    nonclean = train.loc[~train["quote_following"]].copy()
    block_train = _between(nonclean, "2025-01-01", "2025-07-01")
    block_es = _between(nonclean, "2025-07-01", "2025-08-01")
    august = _between(train, "2025-08-01", "2025-09-01")
    september = _between(train, "2025-09-01", "2025-10-01")
    october = _between(train, "2025-10-01", "2025-11-01")
    forward_train = _between(nonclean, "2025-01-01", "2025-08-14")
    forward_es = _between(nonclean, "2025-08-14", "2025-08-21")
    forward_test = _between(nonclean, "2025-08-21", "2025-09-01")

    print("Fitting the blocked August model (train Apr–May, early stop on July)...")
    blocked = fit_model(block_train, MODEL_FEATURES, valid_df=block_es)
    print("Fitting the same split without coordinates...")
    blocked_no_coord = fit_model(block_train, NO_COORD_FEATURES, valid_df=block_es)
    print("Fitting the quote-aware comparison on the same split...")
    quote_model = fit_model(block_train, QUOTE_MODEL_FEATURES, valid_df=block_es)
    print("Fitting the forward August model (train through Aug 13, early stop Aug 14–20)...")
    forward = fit_model(forward_train, MODEL_FEATURES, valid_df=forward_es)

    cities = np.array(sorted(set(train["pickup"]) | set(train["delivery"])))
    held = [str(city) for city in np.random.default_rng(0).choice(cities, size=8, replace=False)]
    held_set = set(held)
    touched = train["pickup"].isin(held_set) | train["delivery"].isin(held_set)
    print(f"City holdout ({', '.join(sorted(held))})...")
    city_train = block_train.loc[~touched.reindex(block_train.index).fillna(False)].copy()
    city_es = block_es.loc[~touched.reindex(block_es.index).fillna(False)].copy()
    city_test = august.loc[touched.reindex(august.index).fillna(False)].copy()
    city_model = fit_model(city_train, MODEL_FEATURES, valid_df=city_es)
    city_model_plain = fit_model(city_train, NO_COORD_FEATURES, valid_df=city_es)

    evaluations = {}
    august_pred = blocked.predict(august)
    evaluations["blocked_august"] = _record(
        "blocked August, coordinates, no quote",
        "Primary check. The booster has not seen August, and August is the "
        "development month whose quote-distance correlation matches November and December.",
        august,
        august_pred,
        block_train,
        block_es,
        blocked.best_iteration,
        MODEL_FEATURES,
    )
    evaluations["blocked_august_no_coordinates"] = _record(
        "blocked August, no coordinates",
        "Same split without lat/lon, to see whether coordinates are doing real work.",
        august,
        blocked_no_coord.predict(august),
        block_train,
        block_es,
        blocked_no_coord.best_iteration,
        NO_COORD_FEATURES,
    )
    evaluations["blocked_august_quote_baseline"] = _record(
        "blocked August, distance x quote",
        "Naive baseline on the same August rows.",
        august,
        quote_baseline(august),
        None,
        None,
        None,
        ["distance", "quote_signal"],
    )
    evaluations["blocked_august_with_quote"] = _record(
        "blocked August, model allowed to use quote",
        "Same split, but the booster also sees quote_signal and the day's correlation. "
        "Training correlations are all strongly positive, so this is an extrapolation test.",
        august,
        quote_model.predict(august),
        block_train,
        block_es,
        quote_model.best_iteration,
        QUOTE_MODEL_FEATURES,
    )
    forward_pred = forward.predict(forward_test)
    evaluations["forward_august"] = _record(
        "August 21-31 after seeing August 1-20",
        "Time-ordered check once two weeks of an August-like month are available to train on. "
        "Closer to the submitted model, which is allowed to see all of August.",
        forward_test,
        forward_pred,
        forward_train,
        forward_es,
        forward.best_iteration,
        MODEL_FEATURES,
    )
    evaluations["forward_august_quote_baseline"] = _record(
        "August 21-31, distance x quote",
        "Baseline on the forward test window.",
        forward_test,
        quote_baseline(forward_test),
        None,
        None,
        None,
        ["distance", "quote_signal"],
    )
    evaluations["october_no_quote"] = _record(
        "October, coordinates, no quote",
        "October's quotes rise with distance, like April, May, and July. "
        "This is a different regime from November and December. Scored with the blocked model.",
        october,
        blocked.predict(october),
        block_train,
        block_es,
        blocked.best_iteration,
        MODEL_FEATURES,
    )
    evaluations["october_with_quote"] = _record(
        "October, model allowed to use quote",
        "Quote helps on October because that month resembles the training months. Not used for submission.",
        october,
        quote_model.predict(october),
        block_train,
        block_es,
        quote_model.best_iteration,
        QUOTE_MODEL_FEATURES,
    )
    evaluations["october_quote_baseline"] = _record(
        "October, distance x quote",
        "Baseline on October.",
        october,
        quote_baseline(october),
        None,
        None,
        None,
        ["distance", "quote_signal"],
    )
    evaluations["september_quote_rule"] = _record(
        "September, distance x quote",
        "Latest quote-following month. The product has no fitted parameters; "
        "the day is selected from quotes and distance only.",
        september,
        quote_baseline(september),
        None,
        None,
        None,
        ["distance", "quote_signal"],
    )
    evaluations["september_if_booster_used"] = _record(
        "September if the booster is used anyway",
        "What the blocked booster would do on a quote-following month. This is why the switch exists.",
        september,
        blocked.predict(september),
        block_train,
        block_es,
        blocked.best_iteration,
        MODEL_FEATURES,
    )

    city_eval = {
        "held_cities": sorted(held),
        "seed": 0,
        "n_test_loads": int(len(city_test)),
        "n_train": int(len(city_train)),
        "n_early_stopping": int(len(city_es)),
        "with_coordinates": regression_metrics(city_test["posted_rate"], city_model.predict(city_test)),
        "without_coordinates": regression_metrics(
            city_test["posted_rate"], city_model_plain.predict(city_test)
        ),
    }
    _show("city holdout with coordinates", city_eval["with_coordinates"])
    _show("city holdout without coordinates", city_eval["without_coordinates"])

    august_view = august.copy()
    august_view["distance_band"] = distance_band(august_view["distance"])
    slices = {
        "by_equipment": slice_metrics(
            august_view, august_pred, "equipment", ["Dry Van", "Flatbed", "Reefer"]
        ),
        "by_distance": slice_metrics(
            august_view,
            august_pred,
            "distance_band",
            ["0-500", "500-1000", "1000-1500", "1500-2000", "2000+"],
        ),
    }

    print(
        f"Refitting on all {len(nonclean):,} non-quote-following rows "
        f"for {blocked.best_iteration} trees..."
    )
    final = fit_model(
        nonclean,
        MODEL_FEATURES,
        valid_df=None,
        num_boost_round=blocked.best_iteration,
        early_stopping_rounds=None,
    )
    if list(final.booster.feature_name()) != MODEL_FEATURES:
        raise RuntimeError(
            f"feature order drifted: {list(final.booster.feature_name())}"
        )

    model_path = root / "models" / "rate_model.txt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    final.booster.save_model(str(model_path))
    city_map, conflicts = build_city_coordinates(train)

    daily_rows = []
    for day, value in daily_train.items():
        daily_rows.append({
            "date": pd.Timestamp(day).strftime("%Y-%m-%d"),
            "qcorr": float(value),
            "group": "quote_following" if value < threshold else "other_development",
            "split": "development",
        })
    for day, value in daily_val.items():
        daily_rows.append({
            "date": pd.Timestamp(day).strftime("%Y-%m-%d"),
            "qcorr": float(value),
            "group": "validation",
            "split": "validation",
        })
    daily_frame = pd.DataFrame(daily_rows)
    daily_frame.to_csv(root / "artifacts" / "daily_quote_correlation.csv", index=False)

    plot_frame = pd.concat(
        [
            daily_train.rename("qcorr").to_frame().assign(
                group=np.where(daily_train.to_numpy() < threshold, "quote_following", "other_development")
            ),
            daily_val.rename("qcorr").to_frame().assign(group="validation"),
        ]
    )
    plot_regime(plot_frame, threshold, root / "artifacts" / "regime_correlation.png")

    eda = build_eda(train, validation, daily_train.rename("qcorr").to_frame())
    eda["coordinate_conflicts"] = conflicts
    eda["validation_qcorr_by_month"] = _qcorr_by_month(daily_val)

    metrics = {
        "target": "posted_rate",
        "seed": 42,
        "objective": "regression_l1",
        "params": LGB_PARAMS,
        "regime": {
            **threshold_info,
            "rule": "A day is quote-following when corr(log(distance), quote_signal) is below the threshold.",
            "development_quote_following_days": int(daily_train.lt(threshold).sum()),
            "development_other_days": int(daily_train.ge(threshold).sum()),
            "validation_quote_following_days": int(daily_val.lt(threshold).sum()),
            "validation_other_days": int(daily_val.ge(threshold).sum()),
            "validation_qcorr_min": float(daily_val.min()),
            "validation_qcorr_max": float(daily_val.max()),
            "august_quote_following_rows": int(august["quote_following"].sum()),
            "september_quote_following_rows": int(september["quote_following"].sum()),
            "september_rows": int(len(september)),
            "october_quote_following_rows": int(october["quote_following"].sum()),
            "october_rows": int(len(october)),
            "blocked_train_months": _months(block_train),
            "blocked_early_stopping_months": _months(block_es),
        },
        "evaluations": evaluations,
        "city_holdout": city_eval,
        "blocked_august_slices": slices,
        "importance_blocked_model": gain_table(blocked),
        "importance_final_model": gain_table(final),
        "final_model": {
            "n_rows": int(len(nonclean)),
            "train_months": _months(nonclean),
            "trees": int(final.best_iteration),
            "trees_selected_on": "July 2025 early stopping of the blocked model, before any August row is fit",
            "weight_median": final.weight_median,
            "market_median": final.market_median,
            "features": MODEL_FEATURES,
            "path": str(model_path.relative_to(root)),
        },
        "eda": eda,
    }

    blocked_mae = evaluations["blocked_august"]["metrics"]["mae"]
    september_mape = evaluations["september_quote_rule"]["metrics"]["mape"]
    if not (-0.7 < threshold < -0.2):
        raise RuntimeError(f"unexpected regime threshold {threshold}")
    if metrics["regime"]["validation_quote_following_days"] != 0:
        raise RuntimeError("validation has quote-following days; the submission path needs another look")
    if blocked_mae > 250 or september_mape > 0.05:
        raise RuntimeError(
            f"sanity check failed: August MAE {blocked_mae:.2f}, September MAPE {september_mape:.4f}"
        )

    write_json(root / "artifacts" / "metrics.json", metrics)
    write_json(
        root / "models" / "model_meta.json",
        {
            "features": MODEL_FEATURES,
            "weight_median": final.weight_median,
            "market_median": final.market_median,
            "regime_threshold": threshold,
            "equipment_levels": ["Dry Van", "Flatbed", "Reefer"],
            "city_coordinates": city_map,
            "best_iteration": int(final.best_iteration),
            "seed": 42,
            "objective": "regression_l1",
        },
    )
    print(f"Wrote {model_path} and artifacts/metrics.json")
    print(
        f"Headline blocked-August MAE ${blocked_mae:.2f}. "
        f"Forward Aug 21-31 MAE ${evaluations['forward_august']['metrics']['mae']:.2f}. "
        f"September quote-rule MAE ${evaluations['september_quote_rule']['metrics']['mae']:.2f}."
    )
    return metrics


if __name__ == "__main__":
    main()
