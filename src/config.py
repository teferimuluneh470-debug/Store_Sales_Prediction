"""
Central configuration file for project paths and constants.

Keeping paths in one place ensures notebooks, scripts, and the Streamlit app
all find files reliably regardless of where you run them from.
"""

from pathlib import Path

# Root directory of the project (two levels up from src/config.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Output directories
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Expected Kaggle "Store Sales - Time Series Forecasting" files
KAGGLE_FILES = [
    "train.csv",
    "test.csv",
    "stores.csv",
    "oil.csv",
    "holidays_events.csv",
    "transactions.csv",
    "sample_submission.csv",
]
