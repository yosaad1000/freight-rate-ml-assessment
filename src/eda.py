"""Summaries computed from the files, so the report does not reuse hand-typed counts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import quote_baseline
from src.model import regression_metrics


def _haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    radius = 3958.8
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * radius * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _month_key(dates: pd.Series) -> pd.Series:
    return pd.to_datetime(dates).dt.strftime("%Y-%m")


def monthly_quote_table(frame: pd.DataFrame) -> list:
    work = frame.copy()
    work["month"] = _month_key(work["date"])
    work["baseline"] = quote_baseline(work)
    work["multiplier"] = work["posted_rate"] / work["baseline"]
    work["rpm"] = work["posted_rate"] / work["distance"]
    rows = []
    for month, sub in work.groupby("month", sort=True):
        metrics = regression_metrics(sub["posted_rate"], sub["baseline"])
        rows.append({
            "month": str(month),
            "n": int(len(sub)),
            "median_market": float(sub["market_index"].median()),
            "median_quote": float(sub["quote_signal"].median()),
            "median_rpm": float(sub["rpm"].median()),
            "median_multiplier": float(sub["multiplier"].median()),
            "share_within_3pct_of_quote": float(np.mean(np.abs(sub["multiplier"] - 1) < 0.03)),
            "quote_baseline_mae": metrics["mae"],
            "quote_baseline_medae": metrics["medae"],
            "quote_baseline_mape": metrics["mape"],
            "quote_baseline_rmse": metrics["rmse"],
        })
    return rows


def city_examples(frame: pd.DataFrame, names: list[str]) -> dict:
    examples = {}
    for name in names:
        hit = frame.loc[frame["pickup"] == name, ["pickup_lat", "pickup_lon"]]
        if hit.empty:
            hit = frame.loc[frame["delivery"] == name, ["delivery_lat", "delivery_lon"]]
            if hit.empty:
                continue
            examples[name] = {"lat": float(hit.iloc[0, 0]), "lon": float(hit.iloc[0, 1])}
        else:
            examples[name] = {"lat": float(hit.iloc[0, 0]), "lon": float(hit.iloc[0, 1])}
    return examples


def build_eda(train: pd.DataFrame, validation: pd.DataFrame, daily_train: pd.DataFrame) -> dict:
    hav = _haversine_miles(
        train["pickup_lat"].to_numpy(),
        train["pickup_lon"].to_numpy(),
        train["delivery_lat"].to_numpy(),
        train["delivery_lon"].to_numpy(),
    )
    distance = train["distance"].to_numpy(dtype=float)
    ratio = distance / np.clip(hav, 1e-6, None)
    train_cities = set(train["pickup"]) | set(train["delivery"])
    val_cities = set(validation["pickup"]) | set(validation["delivery"])
    train_lanes = set(zip(train["pickup"], train["delivery"]))
    unseen_lane = [
        (a, b) not in train_lanes
        for a, b in zip(validation["pickup"], validation["delivery"])
    ]
    lane_std = train.groupby(["pickup", "delivery"])["distance"].std()
    lex = train[(train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne")]
    numeric = train[["distance", "weight", "market_index", "quote_signal", "posted_rate"]]
    return {
        "n_train": int(len(train)),
        "n_validation": int(len(validation)),
        "train_start": train["date"].min(),
        "train_end": train["date"].max(),
        "validation_start": validation["date"].min(),
        "validation_end": validation["date"].max(),
        "train_n_days": int(train["date"].nunique()),
        "validation_n_days": int(validation["date"].nunique()),
        "date_overlap_days": int(len(set(train["date"]) & set(validation["date"]))),
        "train_loads_per_month": {
            str(k): int(v) for k, v in _month_key(train["date"]).value_counts().sort_index().items()
        },
        "validation_loads_per_month": {
            str(k): int(v) for k, v in _month_key(validation["date"]).value_counts().sort_index().items()
        },
        "train_nulls": {col: int(train[col].isna().sum()) for col in train.columns},
        "validation_nulls": {col: int(validation[col].isna().sum()) for col in validation.columns},
        "negative_weight_train": int((train["weight"] < 0).sum()),
        "negative_weight_validation": int((validation["weight"] < 0).sum()),
        "weight_min_train": float(train["weight"].min()),
        "weight_max_train": float(train["weight"].max()),
        "weight_abs_min_train": float(train["weight"].abs().min()),
        "weight_abs_max_train": float(train["weight"].abs().max()),
        "distance_min_train": float(train["distance"].min()),
        "distance_max_train": float(train["distance"].max()),
        "distance_min_validation": float(validation["distance"].min()),
        "distance_max_validation": float(validation["distance"].max()),
        "rate_min": float(train["posted_rate"].min()),
        "rate_max": float(train["posted_rate"].max()),
        "rate_mean": float(train["posted_rate"].mean()),
        "rate_median": float(train["posted_rate"].median()),
        "nonpositive_rate": int((train["posted_rate"] <= 0).sum()),
        "nonpositive_distance": int((train["distance"] <= 0).sum()),
        "duplicate_load_id_train": int(train["load_id"].duplicated().sum()),
        "duplicate_load_id_validation": int(validation["load_id"].duplicated().sum()),
        "same_city_pickup_delivery": int((train["pickup"] == train["delivery"]).sum()),
        "equipment_train": {str(k): int(v) for k, v in train["equipment"].value_counts().items()},
        "equipment_validation": {
            str(k): int(v) for k, v in validation["equipment"].value_counts().items()
        },
        "n_cities_train": int(len(train_cities)),
        "n_cities_validation": int(len(val_cities)),
        "cities_only_in_validation": sorted(val_cities - train_cities),
        "n_lanes_train": int(len(train_lanes)),
        "n_lanes_validation": int(validation.groupby(["pickup", "delivery"]).ngroups),
        "unseen_lane_loads": int(np.sum(unseen_lane)),
        "unseen_lane_share": float(np.mean(unseen_lane)),
        "unseen_city_load_share": float(np.mean(
            ~validation["pickup"].isin(train_cities) | ~validation["delivery"].isin(train_cities)
        )),
        "lane_distance_std_median": float(lane_std.median()),
        "correlation_with_posted_rate": {
            col: float(numeric[col].corr(numeric["posted_rate"]))
            for col in ("distance", "weight", "market_index", "quote_signal")
        },
        "haversine_correlation_with_distance": float(np.corrcoef(hav, distance)[0, 1]),
        "haversine_median_distance_ratio": float(np.median(ratio)),
        "haversine_median_abs_pct_error": float(np.median(np.abs(distance - hav) / distance)),
        "pickup_lat_min": float(train["pickup_lat"].min()),
        "pickup_lat_max": float(train["pickup_lat"].max()),
        "pickup_lon_min": float(train["pickup_lon"].min()),
        "pickup_lon_max": float(train["pickup_lon"].max()),
        "example_coordinates": city_examples(
            pd.concat([train, validation], ignore_index=True),
            ["Phoenix", "Dallas", "Chicago", "Laredo", "Lexington", "Fort Wayne"],
        ),
        "lexington_fort_wayne": {
            "n": int(len(lex)),
            "distance_min": float(lex["distance"].min()) if len(lex) else None,
            "distance_median": float(lex["distance"].median()) if len(lex) else None,
            "distance_max": float(lex["distance"].max()) if len(lex) else None,
            "equipment": {str(k): int(v) for k, v in lex["equipment"].value_counts().items()},
        },
        "market_min_train": float(train["market_index"].min()),
        "market_max_train": float(train["market_index"].max()),
        "market_min_validation": float(validation["market_index"].min()),
        "market_max_validation": float(validation["market_index"].max()),
        "quote_min_train": float(train["quote_signal"].min()),
        "quote_max_train": float(train["quote_signal"].max()),
        "loads_per_day_train_min": int(train.groupby("date").size().min()),
        "loads_per_day_validation_min": int(validation.groupby("date").size().min()),
        "daily_qcorr_by_month": {
            str(month): {
                "min": float(sub["qcorr"].min()),
                "median": float(sub["qcorr"].median()),
                "max": float(sub["qcorr"].max()),
                "n_days": int(len(sub)),
            }
            for month, sub in daily_train.groupby(daily_train.index.to_period("M"))
        },
        "monthly_quote_baseline": monthly_quote_table(train),
        "equipment_median_rpm": {
            str(name): float((sub["posted_rate"] / sub["distance"]).median())
            for name, sub in train.groupby("equipment")
        },
    }
