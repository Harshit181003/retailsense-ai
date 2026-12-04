"""Interactive dashboard.  Run:  streamlit run app/streamlit_app.py"""
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.agent import LLM, ask  # noqa: E402
from src.config import ARTIFACTS_DIR, DB_PATH  # noqa: E402

st.set_page_config(page_title="RetailSense AI", layout="wide")


@st.cache_data
def load(sql: str) -> pd.DataFrame:
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as con:
        return pd.read_sql_query(sql, con)


st.title("RetailSense AI: Demand Forecasting & Insights Agent")
st.caption("28-day demand forecasts for 10 stores × 30 products, with SHAP explanations and an LLM analyst.")

fc = load("SELECT * FROM forecasts")
m = load("SELECT model, AVG(wape) wape, AVG(mae) mae, AVG(bias) bias FROM metrics GROUP BY model ORDER BY wape")

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Forecast explorer", "Explainability", "Ask the AI analyst"])

with tab1:
    lgbm, naive = m.iloc[0], m[m.model.str.startswith("Naive")].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Forecast units (28 days)", f"{fc.predicted.sum():,.0f}")
    c2.metric("Model WAPE (avg of 4 windows)", f"{lgbm.wape:.1%}")
    c3.metric("Error reduction vs naive", f"{1 - lgbm.wape / naive.wape:.0%}")
    c4.metric("Forecast bias", f"{lgbm.bias:+.1%}")
    st.subheader("Model comparison")
    st.dataframe(m.round(3), hide_index=True, width="stretch")
    daily = fc.groupby("date")[["actual", "predicted", "baseline_naive"]].sum().reset_index()
    fig = go.Figure()
    fig.add_scatter(x=daily.date, y=daily.actual, name="Actual", line=dict(color="#222"))
    fig.add_scatter(x=daily.date, y=daily.predicted, name="LightGBM", line=dict(color="#3b6ea5", width=3))
    fig.add_scatter(x=daily.date, y=daily.baseline_naive, name="Naive", line=dict(color="#d98c3a", dash="dash"))
    fig.update_layout(title="Total daily units: hold-out window", height=380, margin=dict(t=40, b=10))
    st.plotly_chart(fig, width="stretch")
    by_cat = fc.groupby("category")[["actual", "predicted"]].sum().reset_index()
    st.bar_chart(by_cat, x="category", y=["actual", "predicted"], stack=False)

with tab2:
    c1, c2 = st.columns(2)
    store = c1.selectbox("Store", sorted(fc.store_id.unique()))
    item = c2.selectbox("Item", sorted(fc.item_id.unique()))
    hist = load(f"SELECT date, sales FROM sales_history WHERE store_id='{store}' AND item_id='{item}' "
                f"AND date >= date((SELECT MIN(date) FROM forecasts), '-90 day') "
                f"AND date < (SELECT MIN(date) FROM forecasts)")
    s = fc[(fc.store_id == store) & (fc.item_id == item)]
    fig = go.Figure()
    fig.add_scatter(x=hist.date, y=hist.sales, name="History", line=dict(color="#aaa"))
    fig.add_scatter(x=s.date, y=s.actual, name="Actual", line=dict(color="#222"))
    fig.add_scatter(x=s.date, y=s.predicted, name="Forecast", line=dict(color="#3b6ea5", width=3))
    fig.update_layout(height=380, margin=dict(t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    d = load(f"SELECT feature, mean_shap FROM series_drivers WHERE store_id='{store}' AND item_id='{item}' "
             f"ORDER BY ABS(mean_shap) DESC LIMIT 8")
    st.subheader("Why this forecast? (average SHAP contribution)")
    st.bar_chart(d.iloc[::-1], x="feature", y="mean_shap", horizontal=True)

with tab3:
    st.subheader("Global feature importance")
    img = ARTIFACTS_DIR / "shap_importance.png"
    if img.exists():
        st.image(str(img))
    st.markdown("- **roll_mean_\\*** = recent demand level · **dow** = weekly pattern · "
                "**holiday / days_to_holiday** = festival effects · **price_rel_to_median** = pricing")

with tab4:
    mode = "LLM (Groq)" if LLM().available else "offline rule-based (set GROQ_API_KEY for free-form questions)"
    st.caption(f"Mode: {mode}")
    examples = ["How accurate is the model?", "Why is the forecast for I07 at S03 what it is?",
                "Which region has the highest forecast?", "Do promotions increase sales?",
                "Top electronics items next month"]
    qtext = st.selectbox("Try an example or type below", examples)
    custom = st.text_input("Your question", value=qtext)
    if st.button("Ask"):
        with st.spinner("Thinking..."):
            res = ask(custom)
        st.success(res["answer"])
        with st.expander("SQL generated"):
            st.code(res["sql"], language="sql")
        st.dataframe(pd.DataFrame(res["rows"]), hide_index=True)
