# RetailSense AI: Demand Forecasting & Explainable Insights Agent

An end-to-end machine learning system that **forecasts 28 days of product demand** for 10 stores × 30 products (300 time series),
**explains every forecast with SHAP**, and lets business users **ask questions in plain English** through an LLM agent
that writes and runs SQL safely.

```
Raw sales ──► Feature engineering ──► LightGBM (Tweedie) ──► Backtest vs baselines ──► SHAP explanations
 (328,800 rows)  (30 leakage-safe features)                     (rolling-origin, 4 windows)       │
                                                                                                  ▼
          Streamlit dashboard ◄── FastAPI REST API ◄── SQLite (forecasts, metrics, drivers) ◄─────┘
                    │                    │
                    └──► AI analyst: question ─► LLM text-to-SQL ─► guardrails ─► read-only query ─► grounded answer
```

## Results (28-day-ahead, item-store-day level)

| Model | WAPE (avg, 4 windows) | Hold-out WAPE | Hold-out MAE |
|---|---|---|---|
| **LightGBM (Tweedie)** | **32.6%** | **32.9%** | **6.95** |
| Seasonal average (last 3 same weekdays) | 41.7% | 39.2% | 8.29 |
| Naive (same weekday, 4 weeks ago) | 50.2% | 47.8% | 10.10 |

**LightGBM cuts forecast error by ~35% vs the naive baseline**, with near-zero bias (−1.7%): no systematic over- or under-stocking.
Daily SKU-level retail demand is very noisy, so WAPE of ~30% at this granularity is typical; error falls sharply once you aggregate to store or weekly level.

![forecast](artifacts/forecast_total.png)

## What's inside

| Layer | File | What it does |
|---|---|---|
| Data | `src/generate_data.py` | Simulates 3 years of daily sales with weekly/yearly seasonality, Indian festivals (Diwali, Holi…), price elasticity, promotions, store growth and over-dispersed noise |
| Features | `src/features.py` | Calendar, cyclical, festival-distance, lag (≥28 days), rolling-mean/std and price features. **Leakage-safe by design** |
| Model | `src/train.py` | LightGBM with Tweedie loss, early stopping, rolling-origin backtesting, 2 baselines, SHAP, MLflow tracking |
| Metrics | `src/metrics.py` | MAE, RMSE, **WAPE**, **bias** |
| AI agent | `src/agent.py` | LLM text-to-SQL with guardrails (SELECT-only, table allow-list, row limit, read-only DB), one self-correction retry, grounded answers, offline fallback |
| API | `api/main.py` | FastAPI: `/forecast`, `/metrics`, `/explain/global`, `/ask` with input validation |
| UI | `app/streamlit_app.py` | KPIs, forecast explorer, SHAP drivers, chat with the AI analyst |
| Tests | `tests/` | Leakage checks, metric correctness, SQL-injection guardrails, agent self-correction (10 tests) |

## Run it

```bash
pip install -r requirements.txt
make all          # generate data -> train -> test   (~1 min on a laptop)
make api          # http://127.0.0.1:8000/docs
make app          # http://localhost:8501
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db   # experiment tracking
```
Optional: copy `.env.example` to `.env` and add a free Groq API key so the AI analyst answers free-form questions
(without a key it answers common questions with a rule-based fallback).

Docker: `docker build -t retailsense . && docker run -p 8000:8000 retailsense`

## Example questions for the AI analyst
- *How accurate is the model?*
- *Why is the forecast for I07 at S03 what it is?*
- *Which region has the highest forecast next month?*
- *Do promotions increase sales, and in which category the most?*

## Using real data
The pipeline only needs columns `date, store_id, item_id, category, region, price, promo, discount_pct, holiday, sales`.
Datasets like Kaggle *Store Item Demand Forecasting* or *M5 (Walmart)* can be mapped to this schema and dropped into `data/sales.csv`.

## Next steps
Probabilistic forecasts (quantile LightGBM for P10/P90 safety stock) · hierarchical reconciliation (store → region) ·
drift monitoring with scheduled retraining · inventory optimisation on top of the forecasts.
