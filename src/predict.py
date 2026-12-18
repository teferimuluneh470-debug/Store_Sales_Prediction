from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR, PROCESSED_DATA_DIR
from src.model_training import predict_recursive_horizon


def main():
    print("1. Loading model metadata...")

    metadata_path = MODELS_DIR / "model_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    model_name = metadata["best_model_name"]
    model_file = metadata["model_files"][model_name]
    feature_cols = metadata["feature_cols"]

    print("Selected model:", model_name)

    print("\n2. Loading trained model...")
    model = joblib.load(MODELS_DIR / model_file)

    print("\n3. Loading test features and historical sales...")
    test_df = pd.read_parquet(
        PROCESSED_DATA_DIR / "test_features.parquet"
    )

    history_df = pd.read_parquet(
        PROCESSED_DATA_DIR / "train_prepared.parquet"
    )

    print("Test rows:", len(test_df))
    print("Historical rows:", len(history_df))

    # Verify required columns
    required = feature_cols + ["id", "date", "store_nbr", "family"]
    missing = [col for col in required if col not in test_df.columns]

    if missing:
        raise ValueError(f"Missing test columns: {missing}")

    # Forecast all 16 days recursively, using prior predictions
    print("\n4. Generating recursive test predictions...")

    predictions = predict_recursive_horizon(
        model=model,
        horizon_df=test_df,
        history_df=history_df,
        feature_cols=feature_cols,
        predicts_log=True,
    )

    # Verify prediction results
    expected_ids = np.sort(test_df["id"].to_numpy())
    actual_ids = predictions["id"].to_numpy()

    if len(predictions) != len(test_df):
        raise ValueError("Prediction row count does not match test data.")

    if not np.array_equal(expected_ids, actual_ids):
        raise ValueError("Prediction IDs do not match test IDs.")

    sales = predictions["predicted_sales"].to_numpy(dtype=np.float64)

    if not np.isfinite(sales).all():
        raise ValueError("Predictions contain invalid values.")

    if (sales < 0).any():
        raise ValueError("Negative sales predictions found.")

    # Create Kaggle submission
    submission = predictions[["id", "predicted_sales"]].rename(
        columns={"predicted_sales": "sales"}
    )

    output_path = Path("submission.csv")
    submission.to_csv(output_path, index=False)

    print("\n5. Submission created successfully!")
    print("File:", output_path.resolve())
    print("Rows:", len(submission))
    print("Columns:", list(submission.columns))
    print("Minimum predicted sales:", round(float(sales.min()), 4))
    print("Maximum predicted sales:", round(float(sales.max()), 4))
    print("Average predicted sales:", round(float(sales.mean()), 4))

    print("\nFirst five predictions:")
    print(submission.head().to_string(index=False))


if __name__ == "__main__":
    main()
