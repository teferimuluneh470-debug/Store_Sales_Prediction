"""
Automated verification tests for Stage 6: Feature Engineering & Zero Leakage.

Run with:
    .\\.venv\\Scripts\\python.exe -m unittest tests/test_feature_engineering.py -v
"""

import unittest

import pandas as pd

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR
from src.feature_engineering import build_feature_datasets, get_feature_columns


class TestFeatureEngineering(unittest.TestCase):
    """Verify engineered datasets, chronological split, and zero data leakage."""

    def test_engineered_files_and_docs_exist(self) -> None:
        """All Stage 6 Parquet outputs and feature docs must exist."""
        for filename in ["train_features.parquet", "valid_features.parquet", "test_features.parquet"]:
            self.assertTrue((PROCESSED_DATA_DIR / filename).exists(), f"Missing {filename}")
        self.assertTrue((REPORTS_DIR / "feature_documentation.md").exists())

    def test_chronological_split_has_no_overlap(self) -> None:
        """Train dates < Valid dates < Test dates with 16-day valid/test horizons."""
        train_f = pd.read_parquet(PROCESSED_DATA_DIR / "train_features.parquet", columns=["date"])
        valid_f = pd.read_parquet(PROCESSED_DATA_DIR / "valid_features.parquet", columns=["date"])
        test_f = pd.read_parquet(PROCESSED_DATA_DIR / "test_features.parquet", columns=["date"])

        self.assertLess(train_f["date"].max(), valid_f["date"].min())
        self.assertLess(valid_f["date"].max(), test_f["date"].min())
        self.assertEqual(valid_f["date"].nunique(), 16)
        self.assertEqual(test_f["date"].nunique(), 16)

    def test_train_features_have_zero_missing_values(self) -> None:
        """After warm-up drop, train_features must have 0 missing values."""
        feature_cols = get_feature_columns()
        train_f = pd.read_parquet(PROCESSED_DATA_DIR / "train_features.parquet", columns=feature_cols + ["sales"])
        self.assertEqual(int(train_f.isna().sum().sum()), 0)

    def test_cutoff_safe_features_have_zero_nans_in_valid_and_test(self) -> None:
        """All non-short-horizon features must be 100% populated in valid and test."""
        short_horizon_lags = {
            "sales_lag_7",
            "sales_lag_14",
            "sales_roll_mean_7",
            "sales_roll_mean_14",
            "sales_roll_mean_28",
            "sales_roll_std_7",
        }
        cutoff_safe_cols = [c for c in get_feature_columns() if c not in short_horizon_lags]

        valid_f = pd.read_parquet(PROCESSED_DATA_DIR / "valid_features.parquet", columns=cutoff_safe_cols)
        test_f = pd.read_parquet(PROCESSED_DATA_DIR / "test_features.parquet", columns=cutoff_safe_cols)

        self.assertEqual(int(valid_f.isna().sum().sum()), 0)
        self.assertEqual(int(test_f.isna().sum().sum()), 0)

    def test_zero_data_leakage_against_corrupted_validation_sales(self) -> None:
        """
        Mathematical zero-leakage test:
        If we replace all validation sales with 999999.0, none of the engineered
        feature columns in valid_features may change at all!
        """
        train_prep = pd.read_parquet(PROCESSED_DATA_DIR / "train_prepared.parquet")
        test_prep = pd.read_parquet(PROCESSED_DATA_DIR / "test_prepared.parquet")
        oil_clean = pd.read_parquet(PROCESSED_DATA_DIR / "oil_clean.parquet")

        # Keep last 90 days for fast in-memory leakage test
        cutoff = train_prep["date"].max() - pd.Timedelta(days=90)
        sub_train = train_prep[train_prep["date"] >= cutoff].copy()
        sub_corrupted = sub_train.copy()
        valid_start = sub_train["date"].max() - pd.Timedelta(days=15)
        sub_corrupted.loc[sub_corrupted["date"] >= valid_start, "sales"] = 999_999.0

        _, valid_orig, _, _ = build_feature_datasets(sub_train, test_prep, oil_clean)
        _, valid_corr, _, _ = build_feature_datasets(sub_corrupted, test_prep, oil_clean)

        feature_cols = get_feature_columns()
        pd.testing.assert_frame_equal(valid_orig[feature_cols], valid_corr[feature_cols])


if __name__ == "__main__":
    unittest.main()
