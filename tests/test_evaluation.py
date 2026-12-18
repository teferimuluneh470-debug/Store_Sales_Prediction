"""
Automated verification tests for Stage 8: Model Evaluation.

Run with:
    .\\.venv\\Scripts\\python.exe -m unittest tests/test_evaluation.py -v
"""

import unittest

import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR
from src.evaluation import MODEL_PRED_COLS
from src.model_training import compute_metrics


class TestStage8Evaluation(unittest.TestCase):
    """Verify Stage 8 evaluation charts, CSV summaries, and report accuracy."""

    def test_evaluation_outputs_exist(self) -> None:
        """All 6 charts, 6 numerical CSVs, and markdown report must exist."""
        expected_charts = [
            "eval_01_actual_vs_predicted.png",
            "eval_02_error_distribution.png",
            "eval_03_store_errors.png",
            "eval_04_family_errors.png",
            "eval_05_horizon_performance.png",
            "eval_06_sales_level_consistency.png",
        ]
        for chart in expected_charts:
            path = FIGURES_DIR / chart
            self.assertTrue(path.exists(), f"Missing evaluation chart: {chart}")
            self.assertGreater(path.stat().st_size, 0, f"Empty chart file: {chart}")

        expected_csvs = [
            "eval_metrics_summary.csv",
            "eval_daily_totals.csv",
            "eval_horizon_errors.csv",
            "eval_store_errors.csv",
            "eval_family_errors.csv",
            "eval_sales_tier_errors.csv",
        ]
        for csv_name in expected_csvs:
            self.assertTrue((REPORTS_DIR / csv_name).exists(), f"Missing evaluation CSV: {csv_name}")

        self.assertTrue((REPORTS_DIR / "model_evaluation_report.md").exists())

    def test_saved_models_untouched(self) -> None:
        """All Stage 7 model artifacts must remain intact."""
        for fname in [
            "decision_tree.joblib",
            "random_forest.joblib",
            "hist_gradient_boosting.joblib",
            "model_metadata.json",
        ]:
            self.assertTrue((MODELS_DIR / fname).exists())

    def test_metrics_match_validation_predictions(self) -> None:
        """eval_metrics_summary.csv must match direct recomputation on validation_predictions.parquet."""
        vp = pd.read_parquet(REPORTS_DIR / "validation_predictions.parquet")
        summary = pd.read_csv(REPORTS_DIR / "eval_metrics_summary.csv")
        self.assertEqual(len(summary), 4)

        y_true = vp["sales"].to_numpy(dtype=np.float64)
        for _, row in summary.iterrows():
            col = MODEL_PRED_COLS[row["model"]]
            recomputed = compute_metrics(y_true, vp[col].to_numpy(dtype=np.float64))
            self.assertAlmostEqual(row["rmsle"], recomputed["rmsle"], places=6)
            self.assertAlmostEqual(row["mae"], recomputed["mae"], places=6)
            self.assertAlmostEqual(row["rmse"], recomputed["rmse"], places=6)

    def test_store_family_horizon_and_tier_coverage(self) -> None:
        """Store errors cover 54 stores, family errors cover 33 families, horizon covers 16 days."""
        store_df = pd.read_csv(REPORTS_DIR / "eval_store_errors.csv")
        family_df = pd.read_csv(REPORTS_DIR / "eval_family_errors.csv")
        horizon_df = pd.read_csv(REPORTS_DIR / "eval_horizon_errors.csv")
        tier_df = pd.read_csv(REPORTS_DIR / "eval_sales_tier_errors.csv")

        self.assertEqual(len(store_df), 54)
        self.assertEqual(len(family_df), 33)
        self.assertEqual(len(horizon_df), 16 * 4)
        self.assertEqual(int(tier_df["row_count"].sum()), 28_512)


if __name__ == "__main__":
    unittest.main()
