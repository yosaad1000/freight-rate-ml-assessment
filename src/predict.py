"""Score the 12,000 validation loads and the fixed December chart.

Validation rows already carry coordinates, quote_signal, and (usually) market_index.
The December file does not. December is one lane with only the date changing, so
market_index is filled with that day's median market_index from the validation
book, and coordinates are looked up from the city table learned on the labeled file.
The regime switch also reads the validation book, because a single chart row cannot
support a within-day correlation.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import (
    attach_day_features,
    daily_quote_correlation,
    day_of_week_num,
    load_loads,
    repo_root,
    write_json,
)
from src.model import FittedModel, apply_regime


def _load_model(root: Path) -> tuple[FittedModel, dict]:
    meta = json.loads((root / "models" / "model_meta.json").read_text())
    booster = lgb.Booster(model_file=str(root / "models" / "rate_model.txt"))
    model = FittedModel(
        booster=booster,
        weight_median=float(meta["weight_median"]),
        market_median=float(meta["market_median"]),
        features=list(meta["features"]),
        best_iteration=int(meta["best_iteration"]),
    )
    return model, meta


def _attach_coordinates(frame: pd.DataFrame, city_map: dict) -> pd.DataFrame:
    out = frame.copy()
    for role, lat_col, lon_col in (
        ("pickup", "pickup_lat", "pickup_lon"),
        ("delivery", "delivery_lat", "delivery_lon"),
    ):
        if lat_col not in out.columns:
            out[lat_col] = np.nan
            out[lon_col] = np.nan
        missing = out[lat_col].isna() | out[lon_col].isna()
        if not missing.any():
            continue
        unknown = sorted(set(out.loc[missing, role].astype(str)) - set(city_map))
        if unknown:
            raise ValueError(f"no coordinates stored for {unknown}")
        out.loc[missing, lat_col] = out.loc[missing, role].map(lambda city: city_map[str(city)]["lat"])
        out.loc[missing, lon_col] = out.loc[missing, role].map(lambda city: city_map[str(city)]["lon"])
    return out


def predict_frame(frame: pd.DataFrame, book: pd.DataFrame, model: FittedModel, meta: dict) -> pd.DataFrame:
    scored = frame.copy()
    book = book.copy()
    daily = daily_quote_correlation(book)
    scored = attach_day_features(scored, daily, float(meta["regime_threshold"]))
    if "market_index" not in scored.columns:
        day_market = book.groupby("date")["market_index"].median()
        scored["market_index"] = scored["date"].map(day_market)
    scored = _attach_coordinates(scored, meta["city_coordinates"])
    scored["predicted_rate"] = apply_regime(scored, model)
    return scored


def _write_validation(root: Path, validation: pd.DataFrame) -> Path:
    template = pd.read_csv(
        root / "data" / "validation_predictions_template.csv",
        dtype={"load_id": str},
    )
    if list(template.columns) != ["load_id", "predicted_rate"]:
        raise RuntimeError(f"template columns changed: {list(template.columns)}")
    by_id = dict(zip(validation["load_id"].astype(str), validation["predicted_rate"].to_numpy(dtype=float)))
    missing = [load_id for load_id in template["load_id"] if load_id not in by_id]
    if missing:
        raise RuntimeError(f"{len(missing)} template ids have no prediction")
    rates = np.round(template["load_id"].map(by_id).to_numpy(dtype=float), 2)
    if not np.isfinite(rates).all() or np.any(rates <= 0):
        raise RuntimeError("validation predictions are not all positive and finite")
    out = pd.DataFrame({"load_id": template["load_id"], "predicted_rate": rates})
    path = root / "validation_predictions.csv"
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
    # Keep the scenario columns as they were read; only the rate is new.
    filled = original.copy()
    filled["predicted_rate"] = rates
    filled["date"] = pd.to_datetime(filled["date"]).dt.strftime("%Y-%m-%d")
    path = root / "data" / "december_chart_inputs.csv"
    filled.to_csv(path, index=False, float_format="%.2f")
    return path


def main() -> dict:
    root = repo_root()
    model, meta = _load_model(root)
    validation = load_loads(root / "data" / "validation.csv")
    december = load_loads(root / "data" / "december_chart_inputs.csv")

    scored_val = predict_frame(validation, validation, model, meta)
    val_path = _write_validation(root, scored_val)

    scored_dec = predict_frame(december, validation, model, meta)
    dec_path = _write_december(root, scored_dec)

    dow = day_of_week_num(scored_dec["date"])
    # Same cents that were written to the chart file.
    rates = np.round(scored_dec["predicted_rate"].to_numpy(dtype=float), 2)
    scored_dec = scored_dec.copy()
    scored_dec["predicted_rate"] = rates
    day_market = validation.groupby("date")["market_index"].median()
    rows = []
    for idx, row in scored_dec.reset_index(drop=True).iterrows():
        rows.append({
            "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
            "dow": int(dow[idx]),
            "market_index": float(day_market.get(pd.Timestamp(row["date"]), np.nan)),
            "qcorr": None if pd.isna(row["qcorr"]) else float(row["qcorr"]),
            "quote_following": bool(row["quote_following"]),
            "predicted_rate": float(row["predicted_rate"]),
        })
    weekend = dow >= 5
    summary = {
        "validation": {
            "n": int(len(scored_val)),
            "min": float(scored_val["predicted_rate"].min()),
            "max": float(scored_val["predicted_rate"].max()),
            "mean": float(scored_val["predicted_rate"].mean()),
            "median": float(scored_val["predicted_rate"].median()),
            "n_quote_following": int(scored_val["quote_following"].sum()),
            "path": str(val_path.relative_to(root)),
        },
        "december": {
            "n": int(len(scored_dec)),
            "min": float(rates.min()),
            "max": float(rates.max()),
            "mean": float(rates.mean()),
            "median": float(np.median(rates)),
            "weekday_mean": float(rates[~weekend].mean()),
            "weekend_mean": float(rates[weekend].mean()),
            "n_quote_following": int(scored_dec["quote_following"].sum()),
            "market_min": float(np.nanmin([row["market_index"] for row in rows])),
            "market_max": float(np.nanmax([row["market_index"] for row in rows])),
            "path": str(dec_path.relative_to(root)),
            "rows": rows,
        },
    }
    write_json(root / "artifacts" / "prediction_summary.json", summary)
    print(
        f"Validation predictions: n={summary['validation']['n']:,} "
        f"min={summary['validation']['min']:.2f} "
        f"median={summary['validation']['median']:.2f} "
        f"max={summary['validation']['max']:.2f} "
        f"quote-following rows={summary['validation']['n_quote_following']}"
    )
    print(
        f"December chart: min={summary['december']['min']:.2f} "
        f"max={summary['december']['max']:.2f} "
        f"weekday mean={summary['december']['weekday_mean']:.2f} "
        f"weekend mean={summary['december']['weekend_mean']:.2f}"
    )
    print(f"Wrote {val_path}")
    print(f"Wrote {dec_path}")
    return summary


if __name__ == "__main__":
    main()
