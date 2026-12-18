"""
Stage 7: Model Development & Leakage-Safe Recursive Forecasting.

Trains and evaluates forecasting models on the chronological split from Stage 6:
1. Simple Baseline: Lag-28 Seasonal Naive (sales 4 weeks earlier)
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor (HistGradientBoostingRegressor)

All ML models predict log(1 + sales) to optimize RMSLE and guarantee
non-negative unit forecasts. Short-horizon lag/rolling features across the
16-day validation horizon are populated step-by-step recursively using prior
predictions (zero leakage of validation sales).
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_log_error, root_mean_squared_error
from sklearn.tree import DecisionTreeRegressor

from src.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from src.feature_engineering import get_feature_columns

TARGET_COL = "sales"
IDENTIFIER_COLS = ["id", "date", "store_nbr", "family", "city", "state", "type"]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute RMSLE, MAE, and RMSE on non-negative sales predictions."""
    y_true_clean = np.clip(np.asarray(y_true, dtype=np.float64), 0.0, None)
    y_pred_clean = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)

    return {
        "rmsle": float(np.sqrt(mean_squared_log_error(y_true_clean, y_pred_clean))),
        "mae": float(mean_absolute_error(y_true_clean, y_pred_clean)),
        "rmse": float(root_mean_squared_error(y_true_clean, y_pred_clean)),
    }


def build_history_buffer(
    history_df: pd.DataFrame,
    horizon_dates: List[pd.Timestamp],
    series_index: pd.MultiIndex,
    window_days: int = 28,
) -> np.ndarray:
    """
    Create a (n_series, window_days + horizon_days) buffer initialized with the
    most recent `window_days` of real historical sales before the forecast window.
    """
    recent_dates = sorted(history_df["date"].unique())[-window_days:]
    if len(recent_dates) < window_days:
        raise ValueError(
            f"Expected at least {window_days} historical dates, found {len(recent_dates)}."
        )

    recent_df = history_df[history_df["date"].isin(recent_dates)]
    pivoted = (
        recent_df.pivot(index=["store_nbr", "family"], columns="date", values="sales")
        .reindex(index=series_index, columns=recent_dates)
    )
    if pivoted.isna().any().any():
        raise ValueError("Missing values found in 28-day historical sales buffer.")

    buffer = np.zeros((len(series_index), window_days + len(horizon_dates)), dtype=np.float32)
    buffer[:, :window_days] = pivoted.to_numpy(dtype=np.float32)
    return buffer


def predict_recursive_horizon(
    model: Any,
    horizon_df: pd.DataFrame,
    history_df: pd.DataFrame,
    feature_cols: List[str],
    predicts_log: bool = True,
) -> pd.DataFrame:
    """
    Predict a multi-day horizon day-by-day without using future ground-truth sales.

    For each day h in the horizon:
    - Recompute short-horizon lag/rolling features from `sales_buffer`
      (which holds real past sales <= cutoff + prior predicted days < h).
    - Predict day h sales and write them into `sales_buffer` for day h+1.
    """
    horizon_work = horizon_df.sort_values(["store_nbr", "family", "date"]).copy()
    horizon_dates = sorted(horizon_work["date"].unique())
    series_pairs = (
        horizon_work[["store_nbr", "family"]]
        .drop_duplicates()
        .sort_values(["store_nbr", "family"])
    )
    series_index = pd.MultiIndex.from_frame(series_pairs)

    window_days = 28
    sales_buffer = build_history_buffer(
        history_df=history_df,
        horizon_dates=horizon_dates,
        series_index=series_index,
        window_days=window_days,
    )

    col_idx = {col: i for i, col in enumerate(feature_cols)}
    pred_parts: List[pd.DataFrame] = []

    for h, current_date in enumerate(horizon_dates):
        idx = window_days + h
        day_slice = (
            horizon_work[horizon_work["date"] == current_date]
            .set_index(["store_nbr", "family"])
            .reindex(series_index)
            .reset_index()
        )

        # Build numeric feature matrix for this day
        X_day = day_slice[feature_cols].to_numpy(dtype=np.float32, copy=True)

        # Populate causal short-horizon lag & rolling features strictly from buffer
        X_day[:, col_idx["sales_lag_7"]] = sales_buffer[:, idx - 7]
        X_day[:, col_idx["sales_lag_14"]] = sales_buffer[:, idx - 14]
        X_day[:, col_idx["sales_roll_mean_7"]] = sales_buffer[:, idx - 7 : idx].mean(axis=1)
        X_day[:, col_idx["sales_roll_mean_14"]] = sales_buffer[:, idx - 14 : idx].mean(axis=1)
        X_day[:, col_idx["sales_roll_mean_28"]] = sales_buffer[:, idx - 28 : idx].mean(axis=1)
        X_day[:, col_idx["sales_roll_std_7"]] = sales_buffer[:, idx - 7 : idx].std(axis=1, ddof=1)

        raw_pred = model.predict(X_day)
        day_pred = np.expm1(raw_pred) if predicts_log else raw_pred
        day_pred = np.clip(day_pred, 0.0, None).astype(np.float32)

        # Feed day h predictions back into buffer for subsequent days
        sales_buffer[:, idx] = day_pred

        day_result = pd.DataFrame(
            {
                "id": day_slice["id"].to_numpy(),
                "date": day_slice["date"].to_numpy(),
                "store_nbr": day_slice["store_nbr"].to_numpy(),
                "family": day_slice["family"].to_numpy(),
                "predicted_sales": day_pred,
            }
        )
        pred_parts.append(day_result)

    return pd.concat(pred_parts, ignore_index=True).sort_values("id").reset_index(drop=True)


def build_models() -> Dict[str, Any]:
    """Instantiate the three Scikit-learn regression models for Stage 7."""
    return {
        "Decision Tree": DecisionTreeRegressor(
            max_depth=14,
            min_samples_leaf=30,
            random_state=42,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=40,
            max_depth=16,
            min_samples_leaf=20,
            max_samples=250_000,
            n_jobs=-1,
            random_state=42,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.08,
            max_leaf_nodes=63,
            min_samples_leaf=50,
            l2_regularization=1.0,
            random_state=42,
        ),
    }


def run_model_training(
    processed_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> pd.DataFrame:
    """Train baseline + 3 ML models, evaluate recursively on validation, and save artifacts."""
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    feature_cols = get_feature_columns()

    print("1. Loading engineered train and validation datasets...")
    train_df = pd.read_parquet(processed_dir / "train_features.parquet")
    valid_df = pd.read_parquet(processed_dir / "valid_features.parquet")

    # Separate features and target cleanly
    X_train = train_df[feature_cols].to_numpy(dtype=np.float32)
    y_train_log = np.log1p(train_df[TARGET_COL].to_numpy(dtype=np.float32))

    # Extract last 35 days of train_df as real history buffer (never touching valid_df sales)
    history_cutoff = train_df["date"].max() - pd.Timedelta(days=35)
    history_df = train_df[train_df["date"] >= history_cutoff][["date", "store_nbr", "family", "sales"]].copy()

    # Align validation ground truth by id for exact metric comparisons
    valid_sorted = valid_df.sort_values("id").reset_index(drop=True)
    y_valid = valid_sorted[TARGET_COL].to_numpy(dtype=np.float64)

    # Free full train_df memory before fitting large ensemble models
    del train_df

    results: List[Dict[str, Any]] = []
    valid_pred_table = valid_sorted[["id", "date", "store_nbr", "family", "sales"]].copy()

    # 2. Evaluate simple seasonal baseline (Lag-28: sales from 4 weeks ago)
    print("2. Evaluating Baseline (Lag-28 Seasonal Naive)...")
    baseline_pred = np.clip(valid_sorted["sales_lag_28"].to_numpy(dtype=np.float64), 0.0, None)
    base_metrics = compute_metrics(y_valid, baseline_pred)
    results.append(
        {
            "model": "Baseline (Lag-28)",
            "rmsle": base_metrics["rmsle"],
            "mae": base_metrics["mae"],
            "rmse": base_metrics["rmse"],
            "train_seconds": 0.0,
        }
    )
    valid_pred_table["pred_baseline_lag28"] = baseline_pred
    print(
        f"   Baseline (Lag-28) -> RMSLE: {base_metrics['rmsle']:.4f} | "
        f"MAE: {base_metrics['mae']:.2f} | RMSE: {base_metrics['rmse']:.2f}"
    )

    # 3. Train & recursively evaluate ML models
    model_filenames = {
        "Decision Tree": "decision_tree.joblib",
        "Random Forest": "random_forest.joblib",
        "HistGradientBoosting": "hist_gradient_boosting.joblib",
    }

    models = build_models()
    for name, model in models.items():
        print(f"3. Training {name} on {X_train.shape[0]:,} rows x {X_train.shape[1]} features...")
        t0 = time.perf_counter()
        model.fit(X_train, y_train_log)
        train_sec = time.perf_counter() - t0

        # Save model immediately
        model_path = models_dir / model_filenames[name]
        joblib.dump(model, model_path)

        # Predict 16-day validation horizon recursively (zero leakage)
        pred_df = predict_recursive_horizon(
            model=model,
            horizon_df=valid_df,
            history_df=history_df,
            feature_cols=feature_cols,
            predicts_log=True,
        )
        y_pred = pred_df["predicted_sales"].to_numpy(dtype=np.float64)
        metrics = compute_metrics(y_valid, y_pred)

        results.append(
            {
                "model": name,
                "rmsle": metrics["rmsle"],
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "train_seconds": round(train_sec, 2),
            }
        )
        col_slug = "pred_" + name.lower().replace(" ", "_")
        valid_pred_table[col_slug] = y_pred

        print(
            f"   {name} -> RMSLE: {metrics['rmsle']:.4f} | "
            f"MAE: {metrics['mae']:.2f} | RMSE: {metrics['rmse']:.2f} "
            f"(trained in {train_sec:.1f}s, saved to {model_path.name})"
        )

    # 4. Save comparison results, validation predictions, and metadata
    comparison_df = pd.DataFrame(results).sort_values("rmsle").reset_index(drop=True)
    comparison_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    valid_pred_table.to_parquet(reports_dir / "validation_predictions.parquet", index=False)

    best_model_name = comparison_df.iloc[0]["model"]
    metadata = {
        "feature_cols": feature_cols,
        "target_col": TARGET_COL,
        "identifier_cols": IDENTIFIER_COLS,
        "best_model_name": best_model_name,
        "model_files": model_filenames,
        "valid_start_date": str(valid_sorted["date"].min().date()),
        "valid_end_date": str(valid_sorted["date"].max().date()),
    }
    (models_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n=== Stage 7 Model Comparison (Sorted by RMSLE) ===")
    print(comparison_df.round(4).to_string(index=False))
    print(f"\nSaved model comparison to: {reports_dir / 'model_comparison.csv'}")
    print(f"Saved trained models & metadata to: {models_dir}")
    return comparison_df


if __name__ == "__main__":
    run_model_training()
