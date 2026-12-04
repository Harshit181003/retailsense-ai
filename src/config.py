"""Central configuration: paths and key modelling constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
RAW_CSV = DATA_DIR / "sales.csv"
DB_PATH = ARTIFACTS_DIR / "retailsense.db"
MODEL_PATH = ARTIFACTS_DIR / "lgbm_model.txt"

# We forecast 28 days ahead in one shot ("direct" forecasting).
# Every lag / rolling feature must therefore look back AT LEAST 28 days,
# otherwise the model would use information it will not have at prediction time.
HORIZON = 28

LAGS = [28, 35, 42, 56, 364]
ROLL_WINDOWS = [7, 28, 56]

CATEGORICAL = ["store_id", "item_id", "category", "region"]
TARGET = "sales"

SEED = 42
