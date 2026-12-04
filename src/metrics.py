"""Forecast accuracy metrics used across the project."""
import numpy as np


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def wape(y, p):
    """Weighted Absolute Percentage Error = sum|error| / sum(actual).
    Preferred over MAPE in retail because MAPE explodes when actual sales are 0 or tiny."""
    denom = np.sum(np.abs(y))
    return float(np.sum(np.abs(y - p)) / denom) if denom else float("nan")


def bias(y, p):
    """Positive = over-forecasting (excess stock), negative = under-forecasting (stock-outs)."""
    denom = np.sum(y)
    return float((np.sum(p) - np.sum(y)) / denom) if denom else float("nan")


def all_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"mae": mae(y, p), "rmse": rmse(y, p), "wape": wape(y, p), "bias": bias(y, p)}
