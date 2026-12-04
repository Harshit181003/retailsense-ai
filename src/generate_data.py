"""
Generate a realistic multi-store retail sales dataset.

Why simulate? It lets us control the "true" drivers of demand (seasonality,
festivals, price, promotions) so we can check that the model and SHAP recover
them. The rest of the pipeline only needs the columns
date, store_id, item_id, category, region, price, promo, discount_pct, holiday, sales
so any real dataset (e.g. Kaggle "Store Item Demand" or M5) with these columns can be swapped in.
"""
import numpy as np
import pandas as pd

from src.config import DATA_DIR, RAW_CSV, SEED

N_STORES = 10
N_ITEMS = 30
START, END = "2023-01-01", "2025-12-31"

CATEGORIES = {
    "Grocery":     dict(base=(20, 60), price=(40, 250),   elasticity=-0.8, festive=1.25),
    "Electronics": dict(base=(2, 8),   price=(800, 15000), elasticity=-1.8, festive=1.90),
    "Apparel":     dict(base=(5, 15),  price=(300, 2500), elasticity=-1.4, festive=1.60),
    "Home":        dict(base=(4, 12),  price=(200, 3000), elasticity=-1.1, festive=1.40),
}
REGIONS = ["North", "South", "East", "West"]

# Approximate Indian festival / sale windows (start, length in days)
FESTIVALS = {
    2023: [("2023-03-07", 2), ("2023-08-15", 1), ("2023-10-20", 5), ("2023-11-10", 5), ("2023-12-25", 1)],
    2024: [("2024-03-24", 2), ("2024-08-15", 1), ("2024-10-10", 5), ("2024-10-29", 5), ("2024-12-25", 1)],
    2025: [("2025-03-13", 2), ("2025-08-15", 1), ("2025-09-30", 5), ("2025-10-18", 5), ("2025-12-25", 1)],
}


def _holiday_flags(dates: pd.DatetimeIndex) -> np.ndarray:
    flags = np.zeros(len(dates), dtype=int)
    for year_list in FESTIVALS.values():
        for start, n in year_list:
            s = pd.Timestamp(start)
            mask = (dates >= s) & (dates < s + pd.Timedelta(days=n))
            flags[mask] = 1
    return flags


def generate(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, END, freq="D")
    t = np.arange(len(dates))
    holiday = _holiday_flags(dates)

    # Shared calendar effects
    dow_effect = np.array([0.90, 0.88, 0.92, 0.97, 1.08, 1.22, 1.18])[dates.dayofweek]
    yearly = 1 + 0.12 * np.sin(2 * np.pi * (dates.dayofyear - 80) / 365.25)   # summer/winter swing
    payday = np.where(dates.day <= 5, 1.08, 1.0)                               # salary-week bump

    cats = list(CATEGORIES)
    items = pd.DataFrame({
        "item_id": [f"I{i:02d}" for i in range(N_ITEMS)],
        "category": [cats[i % len(cats)] for i in range(N_ITEMS)],
    })
    stores = pd.DataFrame({
        "store_id": [f"S{s:02d}" for s in range(N_STORES)],
        "region": [REGIONS[s % len(REGIONS)] for s in range(N_STORES)],
        "store_size": rng.uniform(0.6, 1.5, N_STORES),
        "growth": rng.normal(0.08, 0.06, N_STORES),   # yearly trend per store
    })

    frames = []
    for _, it in items.iterrows():
        cfg = CATEGORIES[it.category]
        base_price = rng.uniform(*cfg["price"])
        item_base = rng.uniform(*cfg["base"])
        for _, st in stores.iterrows():
            # Price follows small random walks with occasional permanent changes
            price = base_price * np.exp(np.cumsum(rng.normal(0, 0.002, len(dates))))
            # Promotions: ~8% of days, more likely around festivals
            promo_p = 0.06 + 0.25 * holiday
            promo = (rng.random(len(dates)) < promo_p).astype(int)
            discount = np.where(promo == 1, rng.choice([0.1, 0.15, 0.2, 0.3], len(dates)), 0.0)
            sell_price = price * (1 - discount)

            trend = (1 + st.growth) ** (t / 365.25)
            festive = np.where(holiday == 1, cfg["festive"], 1.0)
            # Pre-festival build-up for durable goods (people shop ahead)
            pre = np.convolve(holiday, np.ones(10), mode="full")[9:9 + len(dates)]
            pre_boost = 1 + 0.03 * np.clip(pre, 0, 10) * (cfg["festive"] - 1)
            price_effect = (sell_price / base_price) ** cfg["elasticity"]

            mu = (item_base * st.store_size * trend * dow_effect * yearly * payday
                  * festive * pre_boost * price_effect)
            # Gamma-Poisson (negative binomial) noise: realistic over-dispersion
            lam = rng.gamma(shape=8, scale=mu / 8)
            sales = rng.poisson(lam)

            frames.append(pd.DataFrame({
                "date": dates, "store_id": st.store_id, "item_id": it.item_id,
                "category": it.category, "region": st.region,
                "price": sell_price.round(2), "promo": promo,
                "discount_pct": (discount * 100).round(0), "holiday": holiday,
                "sales": sales,
            }))
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    df = generate()
    df.to_csv(RAW_CSV, index=False)
    print(f"Saved {len(df):,} rows -> {RAW_CSV}")
    print(df.groupby("category")["sales"].describe().round(1))
