"""
Training pipeline:
  1. load raw data -> build leakage-safe features
  2. rolling-origin backtest (3 folds x 28 days) vs two baselines
  3. train final LightGBM, evaluate on the last 28 days (hold-out)
  4. explain with SHAP, log everything to MLflow
  5. write history, forecasts, metrics and drivers into SQLite for the API / agent / dashboard
"""
import json
import os
import sqlite3
import warnings

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import ARTIFACTS_DIR, DB_PATH, HORIZON, MODEL_PATH, RAW_CSV, SEED, TARGET  # noqa: E402
from src.features import build_features, feature_columns  # noqa: E402
from src.metrics import all_metrics  # noqa: E402

warnings.filterwarnings("ignore")

PARAMS = dict(
    objective="tweedie",          # sales are non-negative counts with many small values -> Tweedie fits well
    tweedie_variance_power=1.2,
    learning_rate=0.05,
    num_leaves=63,
    min_data_in_leaf=100,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    verbose=-1,
    seed=SEED,
)
N_FOLDS = 3


def split_by_cutoff(df, cutoff):
    """Train: dates <= cutoff - HORIZON (validation window before it), Test: next HORIZON days."""
    test_start = cutoff + pd.Timedelta(days=1)
    test_end = cutoff + pd.Timedelta(days=HORIZON)
    val_start = cutoff - pd.Timedelta(days=HORIZON - 1)
    train = df[df["date"] < val_start]
    val = df[(df["date"] >= val_start) & (df["date"] <= cutoff)]
    test = df[(df["date"] >= test_start) & (df["date"] <= test_end)]
    return train, val, test


def fit(train, val, feats):
    dtrain = lgb.Dataset(train[feats], train[TARGET])
    dval = lgb.Dataset(val[feats], val[TARGET], reference=dtrain)
    return lgb.train(PARAMS, dtrain, num_boost_round=2000, valid_sets=[dval],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def evaluate(test, pred):
    rows = {
        "LightGBM": pred,
        "Naive (same weekday, 4 wks ago)": test["lag_28"].fillna(0).to_numpy(),
        "Seasonal avg (last 3 same weekdays)": test["dow_mean_4w"].fillna(0).to_numpy(),
    }
    return {name: all_metrics(test[TARGET].to_numpy(), p) for name, p in rows.items()}


def main():
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    raw = pd.read_csv(RAW_CSV, parse_dates=["date"])
    df = build_features(raw)
    df = df[df["date"] >= df["date"].min() + pd.Timedelta(days=364 + HORIZON)]  # drop warm-up rows with empty lags
    feats = feature_columns(df)
    last_date = df["date"].max()

    # ---------- 1) Rolling-origin backtest ----------
    metric_rows = []
    for k in range(N_FOLDS + 1, 1, -1):  # folds end before the hold-out window
        cutoff = last_date - pd.Timedelta(days=HORIZON * k)
        tr, va, te = split_by_cutoff(df, cutoff)
        model = fit(tr, va, feats)
        res = evaluate(te, np.clip(model.predict(te[feats]), 0, None))
        for name, m in res.items():
            metric_rows.append({"model": name, "fold": f"backtest_{N_FOLDS - k + 2}", **m})
        print(f"fold cutoff {cutoff.date()} | LightGBM WAPE {res['LightGBM']['wape']:.3f}")

    # ---------- 2) Final model, hold-out = last 28 days ----------
    cutoff = last_date - pd.Timedelta(days=HORIZON)
    tr, va, te = split_by_cutoff(df, cutoff)
    model = fit(tr, va, feats)
    pred = np.clip(model.predict(te[feats]), 0, None)
    res = evaluate(te, pred)
    for name, m in res.items():
        metric_rows.append({"model": name, "fold": "holdout", **m})
    model.save_model(str(MODEL_PATH), num_iteration=model.best_iteration)
    metrics_df = pd.DataFrame(metric_rows)
    print(metrics_df.round(3).to_string(index=False))

    # ---------- 3) Explainability with SHAP ----------
    import shap
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(te[feats])
    shap_df = pd.DataFrame(shap_vals, columns=feats, index=te.index)
    importance = (shap_df.abs().mean().sort_values(ascending=False)
                  .rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"}))

    plt.figure(figsize=(7, 6))
    top = importance.head(15).iloc[::-1]
    plt.barh(top["feature"], top["mean_abs_shap"], color="#3b6ea5")
    plt.title("Global feature importance (mean |SHAP|, log-scale units)")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "shap_importance.png", dpi=140)
    plt.close()

    # Signed drivers per store-item over the forecast window (used by the agent to answer "why")
    keys = pd.DataFrame({"key_store": te["store_id"].astype(str).to_numpy(),
                         "key_item": te["item_id"].astype(str).to_numpy()}, index=te.index)
    drivers = (pd.concat([keys, shap_df], axis=1).groupby(["key_store", "key_item"])[feats].mean()
               .reset_index().melt(id_vars=["key_store", "key_item"], var_name="feature", value_name="mean_shap")
               .rename(columns={"key_store": "store_id", "key_item": "item_id"}))
    drivers = drivers[drivers["mean_shap"].abs() > 1e-4]

    # ---------- 4) Forecast table ----------
    fc = te[["date", "store_id", "item_id", "category", "region", "price", "promo", "holiday"]].copy()
    for c in ["store_id", "item_id", "category", "region"]:
        fc[c] = fc[c].astype(str)
    fc["actual"] = te[TARGET].to_numpy()
    fc["predicted"] = pred.round(2)
    fc["baseline_naive"] = te["lag_28"].to_numpy()
    fc["date"] = fc["date"].dt.strftime("%Y-%m-%d")

    # Sample plot: total daily demand, actual vs forecast
    daily = fc.groupby("date")[["actual", "predicted", "baseline_naive"]].sum()
    hist = raw[(raw["date"] > cutoff - pd.Timedelta(days=90)) & (raw["date"] <= cutoff)].groupby("date")["sales"].sum()
    plt.figure(figsize=(10, 4))
    plt.plot(hist.index, hist.values, color="#999", label="history")
    plt.plot(pd.to_datetime(daily.index), daily["actual"], color="#222", lw=1.5, label="actual (hold-out)")
    plt.plot(pd.to_datetime(daily.index), daily["predicted"], color="#3b6ea5", lw=2, label="LightGBM forecast")
    plt.plot(pd.to_datetime(daily.index), daily["baseline_naive"], color="#d98c3a", ls="--", label="naive baseline")
    plt.axvline(cutoff, color="k", ls=":", lw=1)
    plt.legend()
    plt.title("Total daily units: last 90 days + 28-day hold-out forecast")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "forecast_total.png", dpi=140)
    plt.close()

    # ---------- 5) Persist to SQLite ----------
    hist_out = raw.copy()
    hist_out["date"] = hist_out["date"].dt.strftime("%Y-%m-%d")
    if DB_PATH.exists():
        DB_PATH.unlink()
    with sqlite3.connect(DB_PATH) as con:
        hist_out.to_sql("sales_history", con, index=False)
        fc.to_sql("forecasts", con, index=False)
        metrics_df.to_sql("metrics", con, index=False)
        importance.to_sql("feature_importance", con, index=False)
        drivers.to_sql("series_drivers", con, index=False)
        for t, cols in [("sales_history", "store_id, item_id, date"), ("forecasts", "store_id, item_id, date")]:
            con.execute(f"CREATE INDEX idx_{t} ON {t} ({cols})")

    summary = {"holdout": res, "best_iteration": model.best_iteration, "n_features": len(feats),
               "train_rows": len(tr), "forecast_window": [fc['date'].min(), fc['date'].max()]}
    (ARTIFACTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---------- 6) Experiment tracking (MLflow) ----------
    try:
        import mlflow
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        mlflow.set_tracking_uri(f"sqlite:///{ARTIFACTS_DIR / 'mlflow.db'}")
        mlflow.set_experiment("retailsense-demand-forecast")
        with mlflow.start_run(run_name="lgbm_tweedie_direct28"):
            mlflow.log_params({**PARAMS, "horizon": HORIZON, "n_features": len(feats)})
            for name, m in res.items():
                tag = "lgbm" if name == "LightGBM" else ("naive" if name.startswith("Naive") else "seasonal")
                for k, v in m.items():
                    mlflow.log_metric(f"holdout_{tag}_{k}", v)
            mlflow.log_artifact(str(ARTIFACTS_DIR / "shap_importance.png"))
            mlflow.log_artifact(str(ARTIFACTS_DIR / "forecast_total.png"))
            mlflow.log_artifact(str(MODEL_PATH))
        print("Logged run to MLflow")
    except Exception as e:  # tracking must never break training
        print(f"MLflow logging skipped: {e}")

    print(f"Done. DB -> {DB_PATH}")


if __name__ == "__main__":
    main()
