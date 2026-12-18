"""
Stage 2: Data Collection & Initial Inspection Script.

Loads all seven raw Kaggle CSV files (read-only) and prints:
- Shape (rows and columns)
- Column names and data types
- First 5 rows
- Missing value counts per column
- Duplicate row count
- Date range (for datasets containing a 'date' column)
"""

import pandas as pd

from src.data_loader import load_all_datasets

# Ensure all columns display cleanly without horizontal truncation
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 120)


def inspect_dataframe(name: str, df: pd.DataFrame) -> None:
    """Print a structured Stage 2 summary for a single DataFrame."""
    print("=" * 80)
    print(f"DATASET: {name}.csv")
    print("=" * 80)

    # 1. Rows and columns
    rows, cols = df.shape
    print(f"Shape: {rows:,} rows x {cols} columns")

    # 2. Column names, data types, and missing values
    summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing_count": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(2),
        }
    )
    print("\nColumns, Data Types, and Missing Values:")
    print(summary.to_string())

    # 3. Duplicate records
    duplicate_count = int(df.duplicated().sum())
    print(f"\nDuplicate rows: {duplicate_count:,}")

    # 4. Date range (if 'date' column exists)
    if "date" in df.columns:
        parsed_dates = pd.to_datetime(df["date"], errors="coerce")
        invalid_dates = int(parsed_dates.isna().sum())
        print(
            f"Date range: {parsed_dates.min().date()} to {parsed_dates.max().date()} "
            f"({parsed_dates.nunique():,} unique dates, invalid dates: {invalid_dates})"
        )

    # 5. First 5 rows
    print("\nFirst 5 rows:")
    print(df.head(5).to_string(index=False))
    print()


def main() -> None:
    """Load all seven raw datasets and inspect each one."""
    print("Loading all 7 raw Kaggle datasets from data/raw/...\n")
    datasets = load_all_datasets(parse_dates=False)

    for name, df in datasets.items():
        inspect_dataframe(name, df)

    print("=" * 80)
    print("Stage 2 inspection complete! No files were modified.")
    print("=" * 80)


if __name__ == "__main__":
    main()
