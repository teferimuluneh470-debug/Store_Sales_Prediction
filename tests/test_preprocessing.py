"""
Automated verification tests for Stage 3: Data Preprocessing.

Run with:
    .\\.venv\\Scripts\\python.exe -m unittest tests/test_preprocessing.py -v
"""

import unittest

import pandas as pd

from src.config import KAGGLE_FILES, PROCESSED_DATA_DIR, RAW_DATA_DIR


class TestPreprocessingOutputs(unittest.TestCase):
    """Verify cleaned and prepared datasets in data/processed/."""

    EXPECTED_PROCESSED = [
        "train_clean.parquet",
        "test_clean.parquet",
        "stores_clean.parquet",
        "oil_clean.parquet",
        "holidays_clean.parquet",
        "store_holidays_clean.parquet",
        "transactions_clean.parquet",
        "sample_submission_clean.parquet",
        "train_prepared.parquet",
        "test_prepared.parquet",
    ]

    def test_raw_files_still_intact(self) -> None:
        """All 7 original raw CSVs must remain untouched in data/raw/."""
        for filename in KAGGLE_FILES:
            self.assertTrue(
                (RAW_DATA_DIR / filename).exists(),
                f"Missing original file in data/raw/: {filename}",
            )

    def test_processed_files_exist(self) -> None:
        """All cleaned parquet outputs must exist in data/processed/."""
        for filename in self.EXPECTED_PROCESSED:
            self.assertTrue(
                (PROCESSED_DATA_DIR / filename).exists(),
                f"Missing processed file: {filename}",
            )

    def test_no_missing_values_in_cleaned_datasets(self) -> None:
        """Cleaned and prepared datasets must have zero missing values."""
        for filename in self.EXPECTED_PROCESSED:
            df = pd.read_parquet(PROCESSED_DATA_DIR / filename)
            total_missing = int(df.isna().sum().sum())
            self.assertEqual(
                total_missing,
                0,
                f"Found {total_missing} missing values in {filename}",
            )

    def test_date_columns_are_datetime(self) -> None:
        """All date columns in processed tables must have datetime64 dtype."""
        date_tables = [
            "train_clean.parquet",
            "test_clean.parquet",
            "oil_clean.parquet",
            "holidays_clean.parquet",
            "store_holidays_clean.parquet",
            "transactions_clean.parquet",
            "train_prepared.parquet",
            "test_prepared.parquet",
        ]
        for filename in date_tables:
            df = pd.read_parquet(PROCESSED_DATA_DIR / filename)
            self.assertTrue(
                pd.api.types.is_datetime64_any_dtype(df["date"]),
                f"'date' in {filename} is not datetime64 (found {df['date'].dtype})",
            )

    def test_row_counts_and_no_duplicate_keys(self) -> None:
        """Merges must preserve exact train/test row counts with unique keys."""
        train_prep = pd.read_parquet(PROCESSED_DATA_DIR / "train_prepared.parquet")
        test_prep = pd.read_parquet(PROCESSED_DATA_DIR / "test_prepared.parquet")

        self.assertEqual(len(train_prep), 3_000_888)
        self.assertEqual(len(test_prep), 28_512)
        self.assertEqual(
            int(train_prep.duplicated(subset=["date", "store_nbr", "family"]).sum()),
            0,
        )
        self.assertEqual(
            int(test_prep.duplicated(subset=["date", "store_nbr", "family"]).sum()),
            0,
        )

    def test_no_negative_values(self) -> None:
        """Sales, promotions, transactions, and oil prices must be non-negative."""
        train_prep = pd.read_parquet(PROCESSED_DATA_DIR / "train_prepared.parquet")
        test_prep = pd.read_parquet(PROCESSED_DATA_DIR / "test_prepared.parquet")
        oil = pd.read_parquet(PROCESSED_DATA_DIR / "oil_clean.parquet")
        tx = pd.read_parquet(PROCESSED_DATA_DIR / "transactions_clean.parquet")

        self.assertTrue((train_prep["sales"] >= 0).all())
        self.assertTrue((train_prep["onpromotion"] >= 0).all())
        self.assertTrue((test_prep["onpromotion"] >= 0).all())
        self.assertTrue((oil["dcoilwtico"] > 0).all())
        self.assertTrue((tx["transactions"] >= 0).all())


if __name__ == "__main__":
    unittest.main()
