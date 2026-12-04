"""REST API: serves forecasts, metrics, explanations and the AI agent.
Run:  uvicorn api.main:app --reload   ->  docs at http://127.0.0.1:8000/docs
"""
import sqlite3

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.agent import ask
from src.config import DB_PATH

app = FastAPI(title="RetailSense AI", version="1.0",
              description="Demand forecasting + explainable AI insights agent")


def q(sql: str, params: tuple = ()) -> list[dict]:
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as con:
        return pd.read_sql_query(sql, con, params=params).to_dict(orient="records")


class Question(BaseModel):
    question: str = Field(..., min_length=3, max_length=500,
                          examples=["Why is the forecast for I07 at S03 changing?"])


@app.get("/health")
def health():
    return {"status": "ok", "db": DB_PATH.exists()}


@app.get("/metrics")
def metrics():
    return q("SELECT model, fold, ROUND(mae,3) mae, ROUND(rmse,3) rmse, ROUND(wape,4) wape, ROUND(bias,4) bias FROM metrics")


@app.get("/forecast")
def forecast(store_id: str = Query(..., pattern=r"^S\d{2}$"), item_id: str = Query(..., pattern=r"^I\d{2}$")):
    rows = q("SELECT date, actual, predicted, baseline_naive, promo, holiday FROM forecasts "
             "WHERE store_id=? AND item_id=? ORDER BY date", (store_id, item_id))
    if not rows:
        raise HTTPException(404, "Unknown store/item combination")
    drivers = q("SELECT feature, ROUND(mean_shap,4) mean_shap FROM series_drivers WHERE store_id=? AND item_id=? "
                "ORDER BY ABS(mean_shap) DESC LIMIT 5", (store_id, item_id))
    return {"store_id": store_id, "item_id": item_id,
            "total_forecast": round(sum(r["predicted"] for r in rows), 1),
            "daily": rows, "top_drivers": drivers}


@app.get("/explain/global")
def explain_global(top: int = 15):
    return q("SELECT feature, ROUND(mean_abs_shap,4) importance FROM feature_importance LIMIT ?", (top,))


@app.post("/ask")
def ask_agent(body: Question):
    try:
        return ask(body.question)
    except Exception as e:
        raise HTTPException(400, f"Could not answer: {e}")
