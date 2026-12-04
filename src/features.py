"""
Feature engineering for direct 28-day-ahead forecasting.

Key idea (leakage safety): when we predict day D, the latest sales we really
know are from day D-28. So every sales-based feature is computed on the series
shifted by at least HORIZON days. Calendar, price, promo and holiday features
are allowed for day D itself because they are planned/known in advance.
"""
import numpy as np
import pandas as pd

from src.config import CATEGORICAL, HORIZON, LAGS, ROLL_WINDOWS, TARGET


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    d = df["date"]
    df["dow"] = d.dt.dayofweek
    df["dom"] = d.dt.day
    df["month"] = d.dt.month
    df["weekofyear"] = d.dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["is_payday_week"] = (df["dom"] <= 5).astype(int)
    # Cyclical encoding so December and January are "close"
    df["doy_sin"] = np.sin(2 * np.pi * d.dt.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * d.dt.dayofyear / 365.25)
    return df


def add_event_windows(df: pd.DataFrame) -> pd.DataFrame:
    """Days until next holiday / since last holiday (both known in advance)."""
    cal = df[["date", "holiday"]].drop_duplicates("date").sort_values("date").reset_index(drop=True)
    hol_dates = cal.loc[cal["holiday"] == 1, "date"].to_numpy()
    dates = cal["date"].to_numpy()
    idx_next = np.searchsorted(hol_dates, dates, side="left")
    idx_prev = np.searchsorted(hol_dates, dates, side="right") - 1
    big = 60
    if len(hol_dates) == 0:
        cal["days_to_holiday"] = big
        cal["days_since_holiday"] = big
        return df.merge(cal[["date", "days_to_holiday", "days_since_holiday"]], on="date", how="left")
    nxt = np.where(idx_next < len(hol_dates),
                   (hol_dates[np.minimum(idx_next, len(hol_dates) - 1)] - dates) / np.timedelta64(1, "D"), big)
    prv = np.where(idx_prev >= 0,
                   (dates - hol_dates[np.maximum(idx_prev, 0)]) / np.timedelta64(1, "D"), big)
    cal["days_to_holiday"] = np.clip(nxt, 0, big)
    cal["days_since_holiday"] = np.clip(prv, 0, big)
    return df.merge(cal[["date", "days_to_holiday", "days_since_holiday"]], on="date", how="left")


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)
    g = df.groupby(["store_id", "item_id"], sort=False)[TARGET]
    for lag in LAGS:
        assert lag >= HORIZON, "lag shorter than horizon would leak future information"
        df[f"lag_{lag}"] = g.shift(lag)
    shifted = g.shift(HORIZON)
    key = [df["store_id"], df["item_id"]]
    for w in ROLL_WINDOWS:
        df[f"roll_mean_{w}"] = shifted.groupby(key).transform(lambda s: s.rolling(w, min_periods=1).mean())
    df["roll_std_28"] = shifted.groupby(key).transform(lambda s: s.rolling(28, min_periods=2).std())
    # Same-weekday average over the last 4 known weeks (captures weekly pattern per series)
    df["dow_mean_4w"] = (df[["lag_28", "lag_35", "lag_42"]].mean(axis=1))
    return df


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["store_id", "item_id"])["price"]
    df["price_rel_to_median"] = df["price"] / g.transform("median")
    df["price_change_7d"] = df["price"] / g.shift(7) - 1
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = add_calendar(df)
    df = add_event_windows(df)
    df = add_lag_features(df)
    df = add_price_features(df)
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {"date", TARGET}
    return [c for c in df.columns if c not in exclude]
