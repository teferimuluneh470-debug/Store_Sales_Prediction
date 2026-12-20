

from pathlib import Path
import shutil

import pandas as pd

# Import project configuration
from config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
)

# Project folders
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEPLOYMENT_DIR = PROJECT_ROOT / "deployment_data"

DEPLOYMENT_DIR.mkdir(parents=True, exist_ok=True)

print("Preparing deployment files...")

# 1. Extract the latest 28 days of historical data
print("\n1. Preparing historical data...")

history = pd.read_parquet(
    PROCESSED_DATA_DIR / "train_prepared.parquet",
    columns=["date", "store_nbr", "family", "sales"],
)

latest_dates = sorted(history["date"].unique())[-28:]

history_28 = history[
    history["date"].isin(latest_dates)
].copy()

history_path = DEPLOYMENT_DIR / "history_28_days.parquet"
history_28.to_parquet(history_path, index=False)

print("Historical rows:", len(history_28))

# 2. Copy test features
print("\n2. Copying test features...")

test_source = PROCESSED_DATA_DIR / "test_features.parquet"
test_destination = DEPLOYMENT_DIR / "test_features.parquet"

shutil.copy2(test_source, test_destination)

# 3. Copy the best trained model
print("\n3. Copying best model...")

model_source = MODELS_DIR / "hist_gradient_boosting.joblib"
model_destination = DEPLOYMENT_DIR / "hist_gradient_boosting.joblib"

shutil.copy2(model_source, model_destination)

# 4. Copy model metadata
print("\n4. Copying model metadata...")

metadata_source = MODELS_DIR / "model_metadata.json"
metadata_destination = DEPLOYMENT_DIR / "model_metadata.json"

shutil.copy2(metadata_source, metadata_destination)

# 5. Verify deployment files
print("\n5. Verifying deployment package...")

required_files = [
    "history_28_days.parquet",
    "test_features.parquet",
    "hist_gradient_boosting.joblib",
    "model_metadata.json",
]

for filename in required_files:
    file_path = DEPLOYMENT_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing deployment file: {filename}"
        )

    print(
        f"OK: {filename} "
        f"({file_path.stat().st_size:,} bytes)"
    )

print("\nDeployment preparation completed successfully!")
