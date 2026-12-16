"""Cleaning, regime detection, and the model matrix.

Two facts drive the features.

On some days, posted_rate is distance times quote_signal (within a few
percent on almost every load). On those days, log(distance) and quote_signal
move together: longer hauls are quoted at a lower rate per mile.

On the other days that relationship flips or disappears, and the posted rate
follows distance, equipment, weight, and market instead of the quote. Which
kind of day it is can be read from the quotes alone, before any label is used.
November and December, the days we have to score, look like the second kind.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

EQUIPMENT_LEVELS = ["Dry Van", "Flatbed", "Reefer"]

# Column order is part of the saved model. Do not reorder without retraining.
MODEL_FEATURES = [
    "log_distance",
    "distance",
    "market_filled",
    "market_missing",
    "weight_abs",
    "weight_missing",
    "weight_negative",
    "dow",
    "weekend",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "equipment",
]

# Past rate-per-mile. Appended after MODEL_FEATURES; that order is part of the v2 model.
LANE_FEATURES = ["lane_rpm", "lane_n", "origin_rpm", "origin_n"]
QUOTE_MODEL_FEATURES = MODEL_FEATURES + ["quote_signal", "qcorr"]
NO_COORD_FEATURES = [c for c in MODEL_FEATURES if c not in {
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
}]

MIN_LOADS_FOR_DAY_CORR = 30


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def json_ready(value):
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.floating):
        if np.isnan(value):
            return None
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(payload), indent=2) + "\n")


def day_of_week_num(dates: pd.Series) -> np.ndarray:
    """Monday = 0. Uses the numpy day count so it does not depend on a pandas alias."""
    days = pd.to_datetime(dates).to_numpy(dtype="datetime64[D]").view("int64")
    # 1970-01-01 was a Thursday. Monday=0 makes that day 3, hence +3.
    return ((days + 3) % 7).astype(np.int64)


def load_loads(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "date" not in frame.columns:
        raise ValueError(f"{path} has no date column")
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    for col in ("distance", "weight", "market_index", "quote_signal", "posted_rate",
                "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def daily_quote_correlation(frame: pd.DataFrame) -> pd.Series:
    """Correlation of log(distance) and quote_signal within each day.

    This uses features only. It is the switch between the two pricing regimes.
    """
    values = {}
    for day, sub in frame.groupby("date", sort=True):
        if len(sub) < MIN_LOADS_FOR_DAY_CORR or "quote_signal" not in sub.columns:
            values[day] = np.nan
            continue
        distance = sub["distance"].to_numpy(dtype=float)
        quote = sub["quote_signal"].to_numpy(dtype=float)
        if np.isnan(distance).any() or np.isnan(quote).any():
            ok = ~np.isnan(distance) & ~np.isnan(quote)
            distance, quote = distance[ok], quote[ok]
        if distance.size < MIN_LOADS_FOR_DAY_CORR or np.std(distance) == 0 or np.std(quote) == 0:
            values[day] = np.nan
            continue
        values[day] = float(np.corrcoef(np.log(distance), quote)[0, 1])
    return pd.Series(values, name="qcorr")


def regime_threshold(daily_corr: pd.Series) -> dict:
    """Cut the day-level correlations at the widest gap.

    On this dataset the correlations form two clusters with a wide empty
    gap between them (about -0.72 versus -0.11). The midpoint of that gap
    is the switch. It is computed from quotes and distance, not from rates.
    """
    vals = np.sort(daily_corr.dropna().to_numpy(dtype=float))
    if vals.size < 3:
        raise ValueError("not enough days to place a regime threshold")
    gaps = np.diff(vals)
    index = int(np.argmax(gaps))
    low = float(vals[index])
    high = float(vals[index + 1])
    threshold = float((low + high) / 2.0)
    return {
        "threshold": threshold,
        "gap_low": low,
        "gap_high": high,
        "gap": float(high - low),
        "n_days": int(vals.size),
        "n_quote_following_days": int(np.sum(vals < threshold)),
        "n_other_days": int(np.sum(vals >= threshold)),
    }


def stable_regime_threshold(daily_corr: pd.Series) -> dict:
    """Cut from the negative cluster's right edge, not from the widest gap.

    The widest gap is the right cut once a near-zero month is in the past,
    because that month opens the empty space between about -0.72 and -0.11.
    Before that month the widest gap sits between the negative cluster and the
    positive cluster, and the midpoint falls near zero, where August and
    November live. The negative cluster's right edge is known as soon as
    January exists. The cut is halfway from that edge toward zero, and it is
    not allowed above -0.25.
    """
    info = regime_threshold(daily_corr)
    vals = daily_corr.dropna().astype(float)
    negative = vals[vals < -0.3]
    info["widest_gap_threshold"] = info["threshold"]
    info["rule"] = "widest_gap"
    if len(negative) >= 14:
        edge = float(negative.max())
        info["threshold"] = float(min(edge / 2.0, -0.25))
        info["negative_cluster_max"] = edge
        info["rule"] = "halfway_from_negative_cluster_edge_to_zero"
        info["n_quote_following_days"] = int((vals < info["threshold"]).sum())
        info["n_other_days"] = int((vals >= info["threshold"]).sum())
    return info


def attach_day_features(frame: pd.DataFrame, daily_corr: pd.Series, threshold: float) -> pd.DataFrame:
    out = frame.copy()
    out["qcorr"] = out["date"].map(daily_corr)
    # NaN correlation (a day we cannot diagnose) is treated as not quote-following.
    out["quote_following"] = out["qcorr"].notna() & (out["qcorr"] < threshold)
    return out


def quote_baseline(frame: pd.DataFrame) -> np.ndarray:
    return frame["distance"].to_numpy(dtype=float) * frame["quote_signal"].to_numpy(dtype=float)


def build_city_coordinates(frame: pd.DataFrame) -> tuple[dict, list]:
    """One lat/lon per city, taken from the labeled file.

    Pickup and delivery rows for the same city carry the same coordinates.
    A conflict is recorded rather than averaged away.
    """
    found: dict[str, dict] = {}
    conflicts: list[str] = []
    for role, lat_col, lon_col in (
        ("pickup", "pickup_lat", "pickup_lon"),
        ("delivery", "delivery_lat", "delivery_lon"),
    ):
        for city, sub in frame.groupby(role, sort=True):
            lat = float(sub[lat_col].iloc[0])
            lon = float(sub[lon_col].iloc[0])
            if sub[lat_col].nunique(dropna=True) > 1 or sub[lon_col].nunique(dropna=True) > 1:
                conflicts.append(str(city))
            if city in found:
                if abs(found[city]["lat"] - lat) > 1e-6 or abs(found[city]["lon"] - lon) > 1e-6:
                    conflicts.append(str(city))
            else:
                found[str(city)] = {"lat": lat, "lon": lon}
    return found, sorted(set(conflicts))


def design_matrix(
    frame: pd.DataFrame,
    columns: list[str],
    weight_median: float,
    market_median: float,
) -> pd.DataFrame:
    """Build the model matrix in row order.

    Missing market_index is filled with that day's median inside this frame,
    then with the training median. The missingness flag stays on, so the
    model can tell a filled value from an observed one. Negative weights are
    kept as a flag and then folded to their absolute value.
    """
    distance = frame["distance"].to_numpy(dtype=float)
    if np.isnan(distance).any() or np.any(distance <= 0):
        raise ValueError("distance must be positive and present on every row")
    weight = frame["weight"].to_numpy(dtype=float) if "weight" in frame.columns else np.full(len(frame), np.nan)
    if "market_index" in frame.columns:
        market = frame["market_index"].to_numpy(dtype=float)
    else:
        market = np.full(len(frame), np.nan)
    day_median = (
        pd.Series(market)
        .groupby(pd.to_datetime(frame["date"]).to_numpy())
        .transform("median")
        .to_numpy(dtype=float)
    )
    market_filled = np.where(np.isnan(market), day_median, market)
    market_filled = np.where(np.isnan(market_filled), market_median, market_filled)
    weight_abs = np.abs(weight)
    weight_abs = np.where(np.isnan(weight_abs), weight_median, weight_abs)
    dow = day_of_week_num(frame["date"])
    equipment = pd.Categorical(frame["equipment"], categories=EQUIPMENT_LEVELS)
    if pd.isna(equipment).any():
        unknown = sorted(set(frame["equipment"].astype(str)) - set(EQUIPMENT_LEVELS))
        raise ValueError(f"unknown equipment values: {unknown}")

    pool = {
        "log_distance": np.log(distance),
        "distance": distance,
        "market_filled": market_filled,
        "market_missing": np.isnan(market).astype(np.int64),
        "weight_abs": weight_abs,
        "weight_missing": np.isnan(weight).astype(np.int64),
        "weight_negative": ((~np.isnan(weight)) & (weight < 0)).astype(np.int64),
        "dow": dow,
        "weekend": (dow >= 5).astype(np.int64),
        "pickup_lat": frame["pickup_lat"].to_numpy(dtype=float),
        "pickup_lon": frame["pickup_lon"].to_numpy(dtype=float),
        "delivery_lat": frame["delivery_lat"].to_numpy(dtype=float),
        "delivery_lon": frame["delivery_lon"].to_numpy(dtype=float),
        "equipment": equipment,
        "quote_signal": (
            frame["quote_signal"].to_numpy(dtype=float)
            if "quote_signal" in frame.columns
            else np.full(len(frame), np.nan)
        ),
        "qcorr": (
            frame["qcorr"].to_numpy(dtype=float)
            if "qcorr" in frame.columns
            else np.full(len(frame), np.nan)
        ),
    }
    for column in LANE_FEATURES:
        if column in columns:
            if column not in frame.columns:
                raise ValueError(f"model matrix is missing {column}")
            pool[column] = frame[column].to_numpy(dtype=float)
    matrix = pd.DataFrame({col: pool[col] for col in columns})
    numeric = [c for c in columns if c != "equipment"]
    if matrix[numeric].isna().any().any():
        missing = matrix[numeric].isna().sum()
        missing = missing[missing > 0]
        raise ValueError(f"model matrix has missing values: {missing.to_dict()}")
    return matrix


def fit_medians(frame: pd.DataFrame) -> dict:
    return {
        "weight_median": float(frame["weight"].abs().median()),
        "market_median": float(frame["market_index"].median()),
    }


def _past_mean_count(history: pd.DataFrame, query: pd.DataFrame, key_cols: list[str], value_col: str):
    """Mean and count of value_col on strictly earlier days, by key.

    Same-day rows are excluded. A query with no earlier match is NaN with count 0.
    """
    hist = history.loc[history[value_col].notna(), ["date", value_col, *key_cols]].copy()
    n = len(query)
    if n == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    if hist.empty:
        return np.full(n, np.nan), np.zeros(n)
    if key_cols:
        hist["key"] = hist[key_cols].astype(str).agg("|".join, axis=1)
    else:
        hist["key"] = "*"
    daily = (
        hist.groupby(["key", "date"], as_index=False)
        .agg(vsum=(value_col, "sum"), n=(value_col, "size"))
        .sort_values(["date", "key"])
    )
    daily["csum"] = daily.groupby("key")["vsum"].cumsum()
    daily["ccnt"] = daily.groupby("key")["n"].cumsum()
    daily["date"] = pd.to_datetime(daily["date"])
    query_keys = (
        query[key_cols].astype(str).agg("|".join, axis=1).to_numpy()
        if key_cols
        else np.full(n, "*")
    )
    left = pd.DataFrame({
        "date": pd.to_datetime(query["date"]).to_numpy(),
        "key": query_keys,
        "ord": np.arange(n),
    }).sort_values(["date", "ord"])
    merged = pd.merge_asof(
        left,
        daily,
        on="date",
        by="key",
        allow_exact_matches=False,
        direction="backward",
    ).sort_values("ord")
    mean = (merged["csum"] / merged["ccnt"]).to_numpy(dtype=float)
    count = merged["ccnt"].fillna(0).to_numpy(dtype=float)
    return mean, count


def add_past_lane_rates(history: pd.DataFrame, query: pd.DataFrame) -> pd.DataFrame:
    """Lane and origin rate-per-mile from strictly earlier days.

    history supplies the labels. query is the rows to score. When they are the
    same frame, each row sees only earlier days, including none of its own day.
    An unseen lane falls back to the global past mean. An unseen origin does too.
    """
    out = query.copy()
    hist = history.copy()
    if "posted_rate" not in hist.columns:
        raise ValueError("lane history requires posted_rate")
    hist["rpm"] = hist["posted_rate"].to_numpy(dtype=float) / hist["distance"].to_numpy(dtype=float)
    lane_mean, lane_n = _past_mean_count(hist, out, ["pickup", "delivery"], "rpm")
    origin_mean, origin_n = _past_mean_count(hist, out, ["pickup"], "rpm")
    global_mean, _ = _past_mean_count(hist, out, [], "rpm")
    out["lane_rpm"] = np.where(np.isnan(lane_mean), global_mean, lane_mean)
    out["lane_n"] = lane_n
    out["origin_rpm"] = np.where(np.isnan(origin_mean), global_mean, origin_mean)
    out["origin_n"] = origin_n
    return out
