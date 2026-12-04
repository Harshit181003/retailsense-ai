# RetailSense AI: Interview Guide (read this before every interview)

## 1. The 60-second pitch (memorise this)

> "I built RetailSense AI, an end-to-end demand forecasting system for retail. It predicts how many units of each product
> each store will sell over the next 28 days — 300 product-store combinations, about 3.3 lakh rows of daily data.
> I engineered 30 leakage-safe features, trained a LightGBM model with Tweedie loss, and validated it with rolling-origin
> backtesting. It reduced forecast error by about 35% compared to the naive baseline, with almost zero bias.
> Then I made it explainable with SHAP, so for every product we can say *why* the forecast is high or low.
> On top of that I built an AI analyst: a manager can ask a question in plain English, an LLM converts it to SQL,
> my guardrails check the SQL is safe, it runs on a read-only database, and the LLM answers using only those results.
> Everything is served through a FastAPI backend and a Streamlit dashboard, tracked in MLflow, tested with pytest and Dockerised."

**Why this project matters to a business:** forecast too high → money stuck in unsold stock; forecast too low → empty shelves and lost sales.
Better forecasts = less waste + more revenue. Always say this — interviewers love when you connect ML to money.

---

## 2. Each part explained simply

### Part 1: The data (`src/generate_data.py`)
**What:** 3 years (2023–2025) of daily sales for 10 stores × 30 products in 4 categories (Grocery, Electronics, Apparel, Home) across 4 regions = 328,800 rows.

**Columns:** date, store, item, category, region, price, promo (yes/no), discount %, holiday (yes/no), sales.

**How demand is created:** base demand × store size × growth trend × weekday effect (weekends higher) × yearly season × salary-week bump ×
festival boost (Diwali, Holi, Christmas — Electronics jumps ~90%, Grocery ~25%) × price effect (higher price → fewer sales, called *price elasticity*) + random noise.

**What to say honestly:** "I used a realistic simulated dataset because real retail data is confidential. The advantage is that
I *know* the true drivers, so I could check that the model and SHAP actually discovered them. The pipeline uses a standard
schema, so real data like Walmart M5 can be plugged in."
→ Never pretend this is real company data. Being honest here builds trust.

### Part 2: Feature engineering (`src/features.py`) ← most important part to explain
Features = the clues we give the model.

| Feature group | Examples | Why |
|---|---|---|
| Calendar | day of week, month, week of year, weekend, salary week | Shopping follows the calendar |
| Cyclical | `doy_sin`, `doy_cos` | Converts day-of-year into a circle so 31 Dec and 1 Jan are "close" |
| Festival | holiday, days_to_holiday, days_since_holiday | People shop *before* festivals; sales dip after |
| Lags | sales 28, 35, 42, 56, 364 days ago | Past sales predict future sales; 364 = same day last year |
| Rolling | average of last 7/28/56 days, std of 28 | Current demand level and how volatile it is |
| Price | price vs usual price, price change in 7 days | Cheaper than usual → more sales |

**THE key concept, data leakage:** We forecast 28 days ahead. On the day we make the forecast, we don't know sales from the
next 27 days. So *every* sales-based feature looks back at least 28 days. If I used "yesterday's sales" the model would look
amazing in testing but fail in real life. I even wrote a unit test that checks no lag is shorter than 28 days.
Price, promotions and holidays are allowed because the business plans them in advance.

### Part 3: The model (`src/train.py`)
**LightGBM:** gradient-boosted decision trees. Many small trees are built one after another; each new tree fixes the mistakes of the previous ones.
**Why LightGBM, not deep learning?** It is fast, works great on tabular data, handles categories (store, item) natively, and did very well in
the M5 retail forecasting competition (Walmart data). One global model learns from all 300 series together, so small products learn from big ones.

**Why Tweedie loss?** Sales are counts: never negative, many small values, a few big spikes. Tweedie is designed for exactly that kind of target.
Normal squared-error loss can predict negative sales and is pulled too much by spikes.

**Early stopping:** the model keeps adding trees until the error on a validation period stops improving (stopped at 230 trees). This prevents overfitting.

**Direct forecasting:** one model predicts any day in the next 28 days using only information available today.
(The alternative, recursive forecasting, predicts day 1, then feeds it back to predict day 2 — errors pile up.)

### Part 4: Validation (how I proved it works)
**Never random split time series!** Random split leaks future into training.

**Rolling-origin backtesting:** I pretended to be at 4 different points in time. Each time: train on everything before, predict the next 28 days, measure error.
This shows the model is consistently good, not lucky once.

**Baselines:** a model is only good if it beats something simple:
- Naive: "sales will be the same as the same weekday 4 weeks ago": WAPE 50.2%
- Seasonal average of the last 3 same weekdays: WAPE 41.7%
- **LightGBM: WAPE 32.6% → ~35% less error than naive**

**Metrics:**
- **MAE** = average units wrong per day (6.95 units)
- **RMSE** = like MAE but punishes big misses more
- **WAPE** = total error ÷ total sales. I used it instead of MAPE because MAPE breaks when actual sales are 0 (division by zero) and over-weights tiny products.
- **Bias** = are we over- or under-forecasting overall? −1.7% ≈ balanced, so no systematic over-stock or stock-out.

"Why is WAPE still 33%?" → Daily sales of one product in one store is very noisy (random customers). At store or weekly level the error is much lower. That level of error is normal for daily product-store data; what matters is the big improvement over baselines.

### Part 5: Explainability with SHAP
**Problem:** business won't trust a black box. **SHAP** splits each prediction into contributions from each feature
("+12% because Diwali is near, −5% because price is above usual").

**What SHAP found:** the top drivers were recent demand level (rolling averages), day of week, the product itself, time of year,
price and holidays, which match the real drivers I built into the data. That's my proof the model learned real patterns, not noise.

I saved per-product drivers to the database, so the AI analyst can answer "why".
(Values are in log-scale because Tweedie uses a log link; positive = pushes the forecast above average.)

### Part 6: The AI analyst agent (`src/agent.py`) ← your GenAI talking point
**Flow:** question → LLM writes SQL → **guardrails** → run on read-only DB → LLM writes answer using *only* the returned rows.

**Guardrails (security):**
1. Only `SELECT` allowed; blocks DROP/DELETE/UPDATE etc.
2. Only one statement (stops `; DROP TABLE` injection)
3. Only known tables allowed (allow-list)
4. Automatic row LIMIT
5. Database opened in **read-only mode**, so even if a check is bypassed, nothing can be changed

**Self-correction:** if the SQL fails, the error message is sent back to the LLM once to fix it (tested with a fake LLM).
**Grounding:** the answer prompt says "use ONLY these rows, don't invent data", which reduces hallucination.
**Fallback:** without an API key it uses rule-based answers, so the demo never breaks.
**LLM:** Groq (Llama 3.3 70B), via the OpenAI-compatible API, so I can switch providers by changing one environment variable.

**Why text-to-SQL instead of RAG?** The data is structured numbers. RAG is for searching text documents. For numbers you want exact
calculations from a database, not an LLM guessing from text chunks.

### Part 7: Engineering (what makes it "production-style")
- **FastAPI:** REST endpoints `/forecast`, `/metrics`, `/explain/global`, `/ask`; input validation (store must look like `S03`) and auto docs at `/docs`
- **Streamlit:** dashboard with KPIs, forecast explorer, SHAP drivers, chat
- **MLflow:** logs parameters, metrics, plots and model for every run, so experiments are comparable and reproducible
- **SQLite:** stores history, forecasts, metrics, drivers
- **pytest:** 10 tests (leakage, metrics, SQL security, agent)
- **Docker + Makefile:** one command to build and run anywhere

---

## 3. Likely interview questions and answers

**Q: What was the hardest part?** Avoiding data leakage. My first instinct was to use yesterday's sales, but that's not available 28 days ahead. Designing all features around the forecast horizon was the key decision.

**Q: How would you improve it?** (1) Predict ranges, not one number, using quantile regression (P10/P90) for safety stock. (2) Make store forecasts add up to region forecasts (hierarchical reconciliation). (3) Monitor drift and retrain automatically. (4) Try real data like M5.

**Q: Why not ARIMA/Prophet?** They fit one model per series: 300 models, no sharing between products, and hard to add price/promo features. A global LightGBM learns cross-product patterns and uses all features.

**Q: Why not LSTM/Transformer?** For tabular data of this size, gradient boosting is usually as good or better, much faster, and easier to explain. I'd try deep models (e.g. Temporal Fusion Transformer) with far more data.

**Q: How do you handle new products (cold start)?** Category, price and store features still work; lags are empty, which LightGBM handles. Better: borrow the average pattern of similar products.

**Q: How do you stop the LLM from doing something dangerous?** Five layers of guardrails, and the database itself is read-only.

**Q: How do you stop hallucination?** The LLM answers only from SQL results, the SQL is shown to the user for transparency, and temperature is 0.

**Q: What does promo uplift show?** Electronics sees the biggest jump (~69%), but I'd caution that promotions cluster around festivals, so a simple comparison mixes the two effects. That's correlation, not proof of causation.

**Q: How would this be deployed for real?** Nightly job retrains/scores, writes to a database, API serves the dashboard; Docker on a cloud VM or container service; MLflow for model versions.

---

## 4. Resume bullets (ready to paste)

**RetailSense AI: Demand Forecasting & Explainable AI Analyst** | Python, LightGBM, SHAP, LLM (Groq), FastAPI, Streamlit, MLflow, Docker
- Built an end-to-end 28-day demand forecasting system for 300 store-product series (328K rows) with 30 leakage-safe features; LightGBM (Tweedie) cut forecast error (WAPE) by 35% vs a seasonal-naive baseline, validated with rolling-origin backtesting.
- Added SHAP explainability and an LLM text-to-SQL analyst with 5-layer SQL guardrails, self-correction and grounded answers, letting non-technical users ask questions like "why will sales drop?" in plain English.
- Shipped as a FastAPI service + Streamlit dashboard with MLflow experiment tracking, 10 pytest tests and Docker.
