"""Score November–December with the lane model, without touching the v1 files.

Writes validation_predictions_v2.csv and data/december_chart_inputs_v2.csv.
Lane history is the labeled file through 31 October. Validation rows have no
posted_rate, so they do not update the history.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import (
    LANE_FEATURES,
    add_past_lane_rates,
    attach_day_features,
    daily_quote_correlation,
    day_of_week_num,
    load_loads,
    repo_root,
    write_json,
)
from src.model import FittedModel, apply_regime
from src.predict import _attach_coordinates


def _load(root: Path) -> tuple[FittedModel, dict]:
    meta = json.loads((root / "models" / "model_meta_v2.json").read_text())
    booster = lgb.Booster(model_file=str(root / "models" / "rate_model_v2.txt"))
    model = FittedModel(
        booster=booster,
        weight_median=float(meta["weight_median"]),
        market_median=float(meta["market_median"]),
        features=list(meta["features"]),
        best_iteration=int(meta["best_iteration"]),
        target=str(meta.get("target", "log")),
    )
    return model, meta


def _apply_fills(frame: pd.DataFrame, fills: dict) -> pd.DataFrame:
    out = frame.copy()
    for column in LANE_FEATURES:
        if column not in out.columns:
            raise ValueError(f"missing {column}")
        value = fills.get(column)
        if out[column].isna().any():
            if value is None:
                raise ValueError(f"{column} is missing and no training fill was stored")
            out[column] = out[column].fillna(float(value))
    return out


def _score(frame: pd.DataFrame, history: pd.DataFrame, book: pd.DataFrame, model: FittedModel, meta: dict) -> pd.DataFrame:
    scored = frame.copy()
    if "market_index" not in scored.columns:
        day_market = book.groupby("date")["market_index"].median()
        scored["market_index"] = scored["date"].map(day_market)
    scored = _attach_coordinates(scored, meta["city_coordinates"])
    daily = daily_quote_correlation(book)
    scored = attach_day_features(scored, daily, float(meta["regime_threshold"]))
    scored = add_past_lane_rates(history, scored)
    scored = _apply_fills(scored, meta.get("lane_fills") or {})
    scored["predicted_rate"] = apply_regime(scored, model)
    return scored


def _write_validation(root: Path, validation: pd.DataFrame) -> Path:
    template = pd.read_csv(
        root / "data" / "validation_predictions_template.csv",
        dtype={"load_id": str},
    )
    by_id = dict(zip(validation["load_id"].astype(str), validation["predicted_rate"].to_numpy(dtype=float)))
    missing = [load_id for load_id in template["load_id"] if load_id not in by_id]
    if missing:
        raise RuntimeError(f"{len(missing)} template ids have no prediction")
    rates = np.round(template["load_id"].map(by_id).to_numpy(dtype=float), 2)
    if not np.isfinite(rates).all() or np.any(rates <= 0):
        raise RuntimeError("validation predictions are not all positive and finite")
    out = pd.DataFrame({"load_id": template["load_id"], "predicted_rate": rates})
    path = root / "validation_predictions_v2.csv"
    out.to_csv(path, index=False, float_format="%.2f")
    return path


def _write_december(root: Path, december: pd.DataFrame) -> Path:
    original = pd.read_csv(root / "data" / "december_chart_inputs.csv")
    expected = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    if list(original.columns) != expected:
        raise RuntimeError(f"December columns changed: {list(original.columns)}")
    rates = np.round(december["predicted_rate"].to_numpy(dtype=float), 2)
    if len(rates) != len(original):
        raise RuntimeError("December prediction length does not match the file")
    if not np.isfinite(rates).all() or np.any(rates <= 0):
        raise RuntimeError("December predictions are not all positive and finite")
    filled = original.copy()
    filled["predicted_rate"] = rates
    filled["date"] = pd.to_datetime(filled["date"]).dt.strftime("%Y-%m-%d")
    path = root / "data" / "december_chart_inputs_v2.csv"
    filled.to_csv(path, index=False, float_format="%.2f")
    return path


def main() -> dict:
    root = repo_root()
    model, meta = _load(root)
    history = load_loads(root / "data" / "train_test.csv")
    validation = load_loads(root / "data" / "validation.csv")
    december = load_loads(root / "data" / "december_chart_inputs.csv")

    scored_val = _score(validation, history, validation, model, meta)
    val_path = _write_validation(root, scored_val)
    scored_dec = _score(december, history, validation, model, meta)
    dec_path = _write_december(root, scored_dec)

    rates = np.round(scored_dec["predicted_rate"].to_numpy(dtype=float), 2)
    dow = day_of_week_num(scored_dec["date"])
    weekend = dow >= 5
    day_market = validation.groupby("date")["market_index"].median()
    rows = []
    for idx, row in scored_dec.reset_index(drop=True).iterrows():
        rows.append({
            "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
            "dow": int(dow[idx]),
            "market_index": float(day_market.get(pd.Timestamp(row["date"]), np.nan)),
            "qcorr": None if pd.isna(row["qcorr"]) else float(row["qcorr"]),
            "quote_following": bool(row["quote_following"]),
            "lane_rpm": float(row["lane_rpm"]),
            "lane_n": float(row["lane_n"]),
            "predicted_rate": float(rates[idx]),
        })
    summary = {
        "model": "regime_lane_all",
        "validation": {
            "n": int(len(scored_val)),
            "min": float(np.round(scored_val["predicted_rate"], 2).min()),
            "max": float(np.round(scored_val["predicted_rate"], 2).max()),
            "mean": float(np.round(scored_val["predicted_rate"], 2).mean()),
            "median": float(np.median(np.round(scored_val["predicted_rate"], 2))),
            "n_quote_following": int(scored_val["quote_following"].sum()),
            "path": str(val_path.relative_to(root)),
        },
        "december": {
            "n": int(len(rates)),
            "min": float(rates.min()),
            "max": float(rates.max()),
            "mean": float(rates.mean()),
            "median": float(np.median(rates)),
            "weekday_mean": float(rates[~weekend].mean()),
            "weekend_mean": float(rates[weekend].mean()),
            "n_weekend": int(weekend.sum()),
            "n_quote_following": int(scored_dec["quote_following"].sum()),
            "lane_rpm": float(scored_dec["lane_rpm"].iloc[0]),
            "lane_n": float(scored_dec["lane_n"].iloc[0]),
            "path": str(dec_path.relative_to(root)),
            "rows": rows,
        },
    }
    write_json(root / "artifacts" / "prediction_summary_v2.json", summary)
    print(
        f"Validation v2: n={summary['validation']['n']:,} "
        f"min={summary['validation']['min']:.2f} "
        f"median={summary['validation']['median']:.2f} "
        f"max={summary['validation']['max']:.2f} "
        f"quote-following rows={summary['validation']['n_quote_following']}"
    )
    print(
        f"December v2: min={summary['december']['min']:.2f} "
        f"max={summary['december']['max']:.2f} "
        f"weekday mean={summary['december']['weekday_mean']:.2f} "
        f"weekend mean={summary['december']['weekend_mean']:.2f} "
        f"lane rpm={summary['december']['lane_rpm']:.3f} "
        f"n={summary['december']['lane_n']:.0f}"
    )
    print(f"Wrote {val_path}")
    print(f"Wrote {dec_path}")
    return summary


if __name__ == "__main__":
    main()
