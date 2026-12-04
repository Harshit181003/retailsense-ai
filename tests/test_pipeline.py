import numpy as np
import pandas as pd
import pytest

from src.agent import LLM, ask, validate_sql
from src.config import HORIZON, LAGS
from src.features import build_features
from src.metrics import all_metrics


def _toy():
    dates = pd.date_range("2024-01-01", periods=120)
    return pd.DataFrame({"date": dates, "store_id": "S00", "item_id": "I00", "category": "Grocery",
                         "region": "North", "price": 100.0, "promo": 0, "discount_pct": 0,
                         "holiday": 0, "sales": np.arange(120)})


def test_no_lag_shorter_than_horizon():
    assert min(LAGS) >= HORIZON


def test_features_do_not_leak_future():
    df = build_features(_toy())
    row = df.iloc[100]
    assert row["lag_28"] == 72                       # sales 28 days earlier
    assert row["roll_mean_7"] == np.mean(range(66, 73))  # window ends exactly HORIZON days back


def test_wape_and_bias():
    m = all_metrics([10, 10], [12, 8])
    assert m["wape"] == pytest.approx(0.2) and m["bias"] == pytest.approx(0.0)


@pytest.mark.parametrize("bad", ["DROP TABLE forecasts", "SELECT * FROM forecasts; DELETE FROM metrics",
                                 "SELECT * FROM sqlite_master", "UPDATE metrics SET wape=0"])
def test_sql_guardrails_block_unsafe(bad):
    with pytest.raises(ValueError):
        validate_sql(bad)


def test_sql_guardrails_add_limit():
    assert validate_sql("SELECT * FROM forecasts").endswith("LIMIT 200")


def test_agent_offline_answers(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    res = ask("How accurate is the model?", llm=LLM())
    assert res["mode"] == "rule-based" and "WAPE" in res["answer"]


class FakeLLM(LLM):
    """Simulates an LLM that writes a bad query first, then fixes it after seeing the error."""
    def __init__(self):
        self.api_key, self.calls = "fake", 0

    def chat(self, system, user, json_mode=False):
        self.calls += 1
        if json_mode and self.calls == 1:
            return '{"sql": "SELECT * FROM secret_table"}'
        if json_mode:
            return '{"sql": "SELECT model, AVG(wape) AS wape FROM metrics GROUP BY model"}'
        return "LightGBM has the lowest WAPE."


def test_agent_self_corrects_bad_sql():
    llm = FakeLLM()
    res = ask("Which model is best?", llm=llm)
    assert res["mode"] == "llm" and len(res["rows"]) == 3 and llm.calls == 3
