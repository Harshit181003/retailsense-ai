"""
"Ask your data" insights agent.

Flow for a question such as "Why is item I07 in store S03 forecast to rise?":
  1. LLM turns the question into ONE read-only SQL query (text-to-SQL), given the schema
  2. Guardrails validate the SQL (SELECT only, known tables, row limit) and run it on a READ-ONLY connection
  3. If SQL fails, the error is sent back to the LLM once to self-correct
  4. LLM writes a short business answer grounded ONLY in the returned rows (+ SHAP drivers)

Works with any OpenAI-compatible chat API (Groq by default: set GROQ_API_KEY).
Without a key it falls back to a rule-based router so the demo always runs.
"""
import json
import os
import re
import sqlite3

import httpx
import pandas as pd

from src.config import DB_PATH

ALLOWED_TABLES = {"sales_history", "forecasts", "metrics", "feature_importance", "series_drivers"}
FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum)\b", re.I)
MAX_ROWS = 200

SCHEMA = """
SQLite tables (dates are TEXT 'YYYY-MM-DD'):
- sales_history(date, store_id, item_id, category, region, price, promo, discount_pct, holiday, sales)
    daily units sold 2023-01-01..2025-12-31. store_id like 'S03', item_id like 'I07'.
    category in ('Grocery','Electronics','Apparel','Home'); region in ('North','South','East','West').
- forecasts(date, store_id, item_id, category, region, price, promo, holiday, actual, predicted, baseline_naive)
    28-day hold-out window: model forecast vs actual units and a naive baseline.
- metrics(model, fold, mae, rmse, wape, bias)   accuracy per model and backtest fold ('holdout' = final).
- feature_importance(feature, mean_abs_shap)    global SHAP importance, higher = more influential.
- series_drivers(store_id, item_id, feature, mean_shap)
    average SHAP contribution of each feature for that store-item over the forecast window.
    positive = pushes forecast up, negative = pushes it down (log scale).
Feature glossary: roll_mean_N = avg sales over N days ending 28 days ago; lag_N = sales N days ago;
dow = day of week; holiday / days_to_holiday = festival effects; price_rel_to_median = price vs usual price; promo = promotion running.
"""

SQL_PROMPT = """You are a careful retail data analyst. Write ONE SQLite SELECT query that answers the question.
{schema}
Rules: return only JSON {{"sql": "..."}}. Read-only SELECT/WITH. Aggregate where sensible. Round numbers to 2 decimals.
Always add LIMIT 50 or less. If the question asks "why", also select the top rows from series_drivers ordered by ABS(mean_shap) DESC."""

ANSWER_PROMPT = """You are a retail analytics assistant. Answer the business question in 2-5 sentences using ONLY the data rows given.
Mention concrete numbers. If drivers (SHAP) are present, explain them in plain business language
(e.g. 'roll_mean_56' = recent demand level, 'holiday' = festival effect, 'price_rel_to_median' = pricing).
If the rows do not answer the question, say so honestly. Do not invent data."""


# ----------------------------- guardrails -----------------------------
def validate_sql(sql: str) -> str:
    s = sql.strip().rstrip(";").strip()
    if ";" in s:
        raise ValueError("Only one statement is allowed")
    if not re.match(r"^(select|with)\b", s, re.I):
        raise ValueError("Only SELECT queries are allowed")
    if FORBIDDEN.search(s):
        raise ValueError("Query contains a forbidden keyword")
    tables = set(t.lower() for t in re.findall(r"\b(?:from|join)\s+([a-zA-Z_][\w]*)", s, re.I))
    ctes = set(t.lower() for t in re.findall(r"\b([a-zA-Z_]\w*)\s+as\s*\(", s, re.I))
    unknown = tables - ALLOWED_TABLES - ctes
    if unknown:
        raise ValueError(f"Unknown table(s): {', '.join(sorted(unknown))}")
    if not re.search(r"\blimit\s+\d+\s*$", s, re.I):
        s = f"{s} LIMIT {MAX_ROWS}"
    return s


def run_sql(sql: str, db_path=DB_PATH) -> pd.DataFrame:
    safe = validate_sql(sql)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)   # read-only at the database level too
    try:
        return pd.read_sql_query(safe, con).head(MAX_ROWS)
    finally:
        con.close()


# ----------------------------- LLM client -----------------------------
class LLM:
    def __init__(self):
        self.api_key = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
        self.model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def chat(self, system: str, user: str, json_mode: bool = False) -> str:
        body = {"model": self.model, "temperature": 0,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = httpx.post(f"{self.base_url}/chat/completions", json=body, timeout=60,
                       headers={"Authorization": f"Bearer {self.api_key}"})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


# ----------------------------- agent -----------------------------
def ask(question: str, llm: LLM | None = None) -> dict:
    llm = llm or LLM()
    if not llm.available:
        return rule_based_answer(question)

    system = SQL_PROMPT.format(schema=SCHEMA)
    sql, df, error = None, None, None
    for attempt in range(2):                       # one self-correction retry
        user = question if attempt == 0 else f"{question}\n\nYour previous SQL:\n{sql}\nfailed with: {error}\nFix it."
        try:
            sql = json.loads(llm.chat(system, user, json_mode=True))["sql"]
            df = run_sql(sql)
            error = None
            break
        except Exception as e:
            error = str(e)
    if error:
        return {"answer": f"Sorry, I could not build a valid query ({error}).", "sql": sql, "rows": [], "mode": "llm"}

    rows = df.to_dict(orient="records")
    answer = llm.chat(ANSWER_PROMPT, f"Question: {question}\nSQL used: {sql}\nRows: {json.dumps(rows[:50], default=str)}")
    return {"answer": answer, "sql": sql, "rows": rows, "mode": "llm"}


# ----------------------------- offline fallback -----------------------------
def _ids(q: str):
    s = re.search(r"\bS\d{2}\b", q.upper())
    i = re.search(r"\bI\d{2}\b", q.upper())
    return (s.group(0) if s else None), (i.group(0) if i else None)


FEATURE_TEXT = {
    "roll_mean_56": "recent demand level (8-week average)", "roll_mean_28": "recent demand level (4-week average)",
    "roll_mean_7": "last known week's demand", "dow": "day-of-week pattern", "holiday": "festival/holiday effect",
    "days_to_holiday": "run-up to a festival", "days_since_holiday": "post-festival dip",
    "price_rel_to_median": "current price vs usual price", "promo": "promotion running",
    "discount_pct": "discount depth", "item_id": "product's own baseline popularity",
    "store_id": "store size/footfall", "weekofyear": "time of year", "doy_cos": "yearly seasonality",
    "doy_sin": "yearly seasonality", "lag_364": "same period last year", "is_weekend": "weekend effect",
}


def rule_based_answer(question: str) -> dict:
    q = question.lower()
    store, item = _ids(question)

    if ("why" in q or "driver" in q or "explain" in q) and store and item:
        sql = (f"SELECT feature, ROUND(mean_shap, 3) AS mean_shap FROM series_drivers "
               f"WHERE store_id='{store}' AND item_id='{item}' ORDER BY ABS(mean_shap) DESC LIMIT 5")
        df = run_sql(sql)
        tot = run_sql(f"SELECT ROUND(SUM(predicted),0) AS forecast, SUM(actual) AS actual, "
                      f"SUM(baseline_naive) AS last_month FROM forecasts WHERE store_id='{store}' AND item_id='{item}'")
        parts = [f"{FEATURE_TEXT.get(r.feature, r.feature)} ({'+' if r.mean_shap > 0 else ''}{r.mean_shap})"
                 for r in df.itertuples()]
        t = tot.iloc[0]
        answer = (f"For {item} at {store}, the model forecasts {t.forecast:.0f} units over the next 28 days "
                  f"(actual: {t.actual:.0f}; same window a month earlier: {t.last_month:.0f}). "
                  f"Biggest drivers: {'; '.join(parts)}. SHAP values compare this store-item with the average one: positive pushes its forecast above average, negative below.")
        return {"answer": answer, "sql": sql, "rows": df.to_dict("records"), "mode": "rule-based"}

    if "accura" in q or "error" in q or "wape" in q or "metric" in q:
        sql = "SELECT model, ROUND(AVG(wape),3) AS wape, ROUND(AVG(mae),2) AS mae FROM metrics GROUP BY model ORDER BY wape"
        df = run_sql(sql)
        best, worst = df.iloc[0], df.iloc[-1]
        answer = (f"Across backtests, {best.model} has WAPE {best.wape:.1%} vs {worst.wape:.1%} for "
                  f"{worst.model} — about {(1 - best.wape / worst.wape):.0%} lower error.")
        return {"answer": answer, "sql": sql, "rows": df.to_dict("records"), "mode": "rule-based"}

    if "promo" in q or "discount" in q:
        sql = ("SELECT category, ROUND(AVG(CASE WHEN promo=1 THEN sales END),2) AS avg_promo, "
               "ROUND(AVG(CASE WHEN promo=0 THEN sales END),2) AS avg_no_promo FROM sales_history GROUP BY category")
        df = run_sql(sql)
        df["uplift_pct"] = ((df.avg_promo / df.avg_no_promo - 1) * 100).round(1)
        top = df.sort_values("uplift_pct", ascending=False).iloc[0]
        answer = (f"Promotions lift average daily sales most in {top.category} (+{top.uplift_pct}%). "
                  "Note: this is a simple comparison; promos also cluster around festivals.")
        return {"answer": answer, "sql": sql, "rows": df.to_dict("records"), "mode": "rule-based"}

    if "region" in q:
        sql = ("SELECT region, ROUND(SUM(predicted),0) AS forecast_units, SUM(actual) AS actual_units "
               "FROM forecasts GROUP BY region ORDER BY forecast_units DESC")
        df = run_sql(sql)
        return {"answer": f"{df.iloc[0].region} has the highest 28-day forecast ({df.iloc[0].forecast_units:,.0f} units).",
                "sql": sql, "rows": df.to_dict("records"), "mode": "rule-based"}

    # default: top items by forecast, optionally filtered by store / category
    where, label = [], []
    if store:
        where.append(f"store_id='{store}'")
        label.append(f"store {store}")
    for c in ["grocery", "electronics", "apparel", "home"]:
        if c in q:
            where.append(f"category='{c.title()}'")
            label.append(c.title())
    w = f"WHERE {' AND '.join(where)}" if where else ""
    sql = (f"SELECT item_id, category, ROUND(SUM(predicted),0) AS forecast_units, "
           f"ROUND(SUM(predicted) - SUM(baseline_naive),0) AS change_vs_last_month "
           f"FROM forecasts {w} GROUP BY item_id, category ORDER BY forecast_units DESC LIMIT 5")
    df = run_sql(sql)
    lst = ", ".join(f"{r.item_id} ({r.category}, {r.forecast_units:,.0f})" for r in df.itertuples())
    return {"answer": f"Top items by 28-day forecast{' (' + ', '.join(label) + ')' if label else ''}: {lst}. "
                      "(Offline mode: set GROQ_API_KEY for free-form questions.)",
            "sql": sql, "rows": df.to_dict("records"), "mode": "rule-based"}


if __name__ == "__main__":
    import sys
    print(json.dumps(ask(" ".join(sys.argv[1:]) or "How accurate is the model?"), indent=2, default=str))
