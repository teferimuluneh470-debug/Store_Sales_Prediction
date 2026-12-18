"""
Automated verification tests for Stage 7: Model Development & Recursive Forecasting.

Run with:
    .\\.venv\\Scripts\\python.exe -m unittest tests/test_models.py -v
"""

import json
import unittest

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from src.feature_engineering import get_feature_columns
from src.model_training import compute_metrics, predict_recursive_horizon


class TestStage7Models(unittest.TestCase):
    """Verify saved models, comparison results, and leakage-free recursive forecasting."""

    def test_saved_models_and_reports_exist(self) -> None:
        """All trained model files, metadata, and comparison tables must exist."""
        expected_models = [
            "decision_tree.joblib",
            "random_forest.joblib",
            "hist_gradient_boosting.joblib",
            "model_metadata.json",
        ]
        for filename in expected_models:
            self.assertTrue((MODELS_DIR / filename).exists(), f"Missing model artifact: {filename}")

        self.assertTrue((REPORTS_DIR / "model_comparison.csv").exists())
        self.assertTrue((REPORTS_DIR / "validation_predictions.parquet").exists())

    def test_model_comparison_metrics_are_valid(self) -> None:
        """Model comparison must include all 4 models with valid finite metrics."""
        comp = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
        self.assertEqual(len(comp), 4)
        self.assertTrue({"Baseline (Lag-28)", "Decision Tree", "Random Forest", "HistGradientBoosting"}.issubset(set(comp["model"])))
        self.assertTrue(np.isfinite(comp[["rmsle", "mae", "rmse"]]).all().all())
        self.assertTrue((comp["rmsle"] > 0).all())

    def test_validation_predictions_non_negative_and_complete(self) -> None:
        """Validation predictions must match 28,512 rows with no NaNs or negatives."""
        preds = pd.read_parquet(REPORTS_DIR / "validation_predictions.parquet")
        self.assertEqual(len(preds), 28_512)
        self.assertEqual(int(preds.isna().sum().sum()), 0)
        pred_cols = [c for c in preds.columns if c.startswith("pred_")]
        self.assertGreaterEqual(len(pred_cols), 4)
        for col in pred_cols:
            self.assertTrue((preds[col] >= 0).all(), f"Negative prediction found in {col}")

    def test_recursive_forecasting_has_zero_leakage(self) -> None:
        """
        Corrupting validation ground-truth sales must NOT change recursive
        predictions at all!
        """
        metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
        feature_cols = metadata["feature_cols"]
        model = joblib.load(MODELS_DIR / "hist_gradient_boosting.joblib")

        train_df = pd.read_parquet(PROCESSED_DATA_DIR / "train_features.parquet")
        history_cutoff = train_df["date"].max() - pd.Timedelta(days=35)
        history_df = train_df[train_df["date"] >= history_cutoff][["date", "store_nbr", "family", "sales"]].copy()
        del train_df

        valid_orig = pd.read_parquet(PROCESSED_DATA_DIR / "valid_features.parquet")
        valid_corrupted = valid_orig.copy()
        valid_corrupted["sales"] = 999_999.0

        pred_orig = predict_recursive_horizon(model, valid_orig, history_df, feature_cols, predicts_log=True)
        pred_corr = predict_recursive_horizon(model, valid_corrupted, history_df, feature_cols, predicts_log=True)

        pd.testing.assert_frame_equal(pred_orig, pred_corr)

    def test_compute_metrics_consistency(self) -> None:
        """Verify RMSLE, MAE, and RMSE calculation on simple known arrays."""
        y_true = np.array([0.0, 10.0, 100.0])
        y_pred = np.array([0.0, 10.0, 100.0])
        m = compute_metrics(y_true, y_pred)
        self.assertAlmostEqual(m["rmsle"], 0.0, places=7)
        self.assertAlmostEqual(m["mae"], 0.0, places=7)
        self.assertAlmostEqual(m["rmse"], 0.0, places=7)


if __name__ == "__main__":
    unittest.main()
