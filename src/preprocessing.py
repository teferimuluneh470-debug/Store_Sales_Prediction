"""
Stage 3: Data Preprocessing Module.

Cleans all seven Kaggle Store Sales datasets without modifying raw CSV files,
handles missing values and inconsistencies, converts dates to datetime,
builds leak-free store/oil/holiday merges, and saves cleaned outputs into
`data/processed/`.
"""

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.data_loader import load_all_datasets


def _strip_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing whitespace from all string/object columns."""
    cleaned = df.copy()
    text_cols = cleaned.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        cleaned[col] = cleaned[col].astype("string").str.strip()
    return cleaned


def clean_stores(stores_df: pd.DataFrame) -> pd.DataFrame:
    """Clean store metadata (strip whitespace, ensure unique store_nbr)."""
    df = _strip_text_columns(stores_df)
    df = df.drop_duplicates(subset=["store_nbr"]).sort_values("store_nbr").reset_index(drop=True)
    df["store_nbr"] = df["store_nbr"].astype("int16")
    df["cluster"] = df["cluster"].astype("int16")
    return df


def clean_oil(oil_df: pd.DataFrame, start_date: pd.Timestamp, end_date: pd.Timestamp) -> pd.DataFrame:
    """
    Clean daily oil prices and fill missing values without future leakage.

    1. Convert 'date' to datetime and drop duplicate dates.
    2. Expand to a complete daily calendar from `start_date` to `end_date`
       (because oil markets close on weekends and some holidays).
    3. Forward-fill (`ffill`) missing prices so weekends/holidays inherit
       the most recent past closing price.
    4. Back-fill (`bfill`) only for initial leading NaN(s) (e.g., 2013-01-01).
    """
    df = oil_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date"]).sort_values("date")

    full_dates = pd.DataFrame({"date": pd.date_range(start=start_date, end=end_date, freq="D")})
    df = full_dates.merge(df, on="date", how="left")

    df["dcoilwtico"] = df["dcoilwtico"].ffill().bfill()
    return df.reset_index(drop=True)


def clean_holidays(holidays_df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean holidays_events table.

    - Convert 'date' to datetime and strip text whitespace.
    - Drop exact duplicates if present.
    - Add `is_active_holiday`: False if the holiday was transferred to another
      date (`transferred == True`) or if the row is a Saturday makeup `Work Day`.
    """
    df = _strip_text_columns(holidays_df)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates().sort_values("date").reset_index(drop=True)
    df["transferred"] = df["transferred"].astype(bool)

    df["is_active_holiday"] = (~df["transferred"]) & (df["type"] != "Work Day")
    return df


def build_store_holiday_lookup(
    holidays_clean: pd.DataFrame,
    stores_clean: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a 1-row-per-(date, store_nbr) holiday lookup table.

    Matching rules:
    - National events apply to all 54 stores.
    - Regional events apply only to stores in the matching `state`.
    - Local events apply only to stores in the matching `city`.

    Multiple events on the same (date, store_nbr) are aggregated with `max()`
    so merging onto sales rows never creates duplicate rows.
    """
    active = holidays_clean[holidays_clean["is_active_holiday"]].copy()
    work_days = holidays_clean[holidays_clean["type"] == "Work Day"][["date"]].drop_duplicates()
    work_days["is_work_day"] = 1

    # National (excluding Work Day)
    nat = active[active["locale"] == "National"][["date", "type"]].copy()
    nat["key"] = 1
    stores_key = stores_clean[["store_nbr"]].copy()
    stores_key["key"] = 1
    nat_expanded = nat.merge(stores_key, on="key").drop(columns=["key"])
    nat_expanded["is_national_holiday"] = (nat_expanded["type"] != "Event").astype("int8")
    nat_expanded["is_regional_holiday"] = 0
    nat_expanded["is_local_holiday"] = 0
    nat_expanded["is_event"] = (nat_expanded["type"] == "Event").astype("int8")

    # Regional (match state)
    reg = active[active["locale"] == "Regional"][["date", "type", "locale_name"]].copy()
    reg_expanded = reg.merge(
        stores_clean[["store_nbr", "state"]],
        left_on="locale_name",
        right_on="state",
        how="inner",
    )
    reg_expanded["is_national_holiday"] = 0
    reg_expanded["is_regional_holiday"] = (reg_expanded["type"] != "Event").astype("int8")
    reg_expanded["is_local_holiday"] = 0
    reg_expanded["is_event"] = (reg_expanded["type"] == "Event").astype("int8")

    # Local (match city)
    loc = active[active["locale"] == "Local"][["date", "type", "locale_name"]].copy()
    loc_expanded = loc.merge(
        stores_clean[["store_nbr", "city"]],
        left_on="locale_name",
        right_on="city",
        how="inner",
    )
    loc_expanded["is_national_holiday"] = 0
    loc_expanded["is_regional_holiday"] = 0
    loc_expanded["is_local_holiday"] = (loc_expanded["type"] != "Event").astype("int8")
    loc_expanded["is_event"] = (loc_expanded["type"] == "Event").astype("int8")

    cols = [
        "date",
        "store_nbr",
        "is_national_holiday",
        "is_regional_holiday",
        "is_local_holiday",
        "is_event",
    ]
    combined = pd.concat(
        [nat_expanded[cols], reg_expanded[cols], loc_expanded[cols]],
        ignore_index=True,
    )
    combined["is_holiday"] = (
        (combined["is_national_holiday"] == 1)
        | (combined["is_regional_holiday"] == 1)
        | (combined["is_local_holiday"] == 1)
    ).astype("int8")

    # Aggregate to guarantee unique (date, store_nbr)
    lookup = (
        combined.groupby(["date", "store_nbr"], as_index=False)
        .max()
    )

    # Add makeup Work Day flag across all stores
    work_expanded = work_days.merge(stores_clean[["store_nbr"]], how="cross")
    lookup = lookup.merge(work_expanded, on=["date", "store_nbr"], how="outer")

    flag_cols = [
        "is_holiday",
        "is_national_holiday",
        "is_regional_holiday",
        "is_local_holiday",
        "is_event",
        "is_work_day",
    ]
    for col in flag_cols:
        lookup[col] = lookup[col].fillna(0).astype("int8")

    return lookup.sort_values(["date", "store_nbr"]).reset_index(drop=True)


def clean_transactions(transactions_df: pd.DataFrame) -> pd.DataFrame:
    """Clean daily store transaction counts."""
    df = transactions_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date", "store_nbr"]).sort_values(["date", "store_nbr"])
    df["store_nbr"] = df["store_nbr"].astype("int16")
    df["transactions"] = df["transactions"].clip(lower=0).astype("int32")
    return df.reset_index(drop=True)


def clean_sales_table(sales_df: pd.DataFrame, is_train: bool) -> pd.DataFrame:
    """Clean train or test table (convert date, strip text, check keys, fix types)."""
    df = _strip_text_columns(sales_df)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date", "store_nbr", "family"])
    df["store_nbr"] = df["store_nbr"].astype("int16")
    df["onpromotion"] = df["onpromotion"].clip(lower=0).astype("int32")
    if is_train:
        df["sales"] = df["sales"].clip(lower=0).astype("float32")
    return df.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)


def merge_context_tables(
    sales_clean: pd.DataFrame,
    stores_clean: pd.DataFrame,
    oil_clean: pd.DataFrame,
    store_holidays: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge store metadata, daily oil price, and store-specific holiday flags
    onto `train_clean` or `test_clean`.

    Note: `transactions` is intentionally NOT merged here because it is not
    available for future test dates (preventing data leakage).
    """
    merged = sales_clean.merge(stores_clean, on="store_nbr", how="left")
    merged = merged.merge(oil_clean, on="date", how="left")
    merged = merged.merge(store_holidays, on=["date", "store_nbr"], how="left")

    holiday_cols = [
        "is_holiday",
        "is_national_holiday",
        "is_regional_holiday",
        "is_local_holiday",
        "is_event",
        "is_work_day",
    ]
    for col in holiday_cols:
        merged[col] = merged[col].fillna(0).astype("int8")

    return merged


def run_preprocessing(
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> Dict[str, Tuple[int, int]]:
    """
    Execute the complete Stage 3 preprocessing pipeline and save cleaned
    datasets to `data/processed/`.
    """
    processed_dir.mkdir(parents=True, exist_ok=True)

    print("1. Loading raw datasets (read-only)...")
    raw = load_all_datasets(data_dir=raw_dir, parse_dates=False)

    print("2. Cleaning individual tables and converting dates...")
    stores_clean = clean_stores(raw["stores"])
    train_clean = clean_sales_table(raw["train"], is_train=True)
    test_clean = clean_sales_table(raw["test"], is_train=False)

    min_date = min(train_clean["date"].min(), test_clean["date"].min())
    max_date = max(train_clean["date"].max(), test_clean["date"].max())
    oil_clean = clean_oil(raw["oil"], start_date=min_date, end_date=max_date)

    holidays_clean = clean_holidays(raw["holidays_events"])
    store_holidays = build_store_holiday_lookup(holidays_clean, stores_clean)
    transactions_clean = clean_transactions(raw["transactions"])
    sample_submission_clean = raw["sample_submission"].drop_duplicates(subset=["id"]).reset_index(drop=True)

    print("3. Preparing ML-ready merged train & test base datasets...")
    train_prepared = merge_context_tables(train_clean, stores_clean, oil_clean, store_holidays)
    test_prepared = merge_context_tables(test_clean, stores_clean, oil_clean, store_holidays)

    outputs = {
        "train_clean.parquet": train_clean,
        "test_clean.parquet": test_clean,
        "stores_clean.parquet": stores_clean,
        "oil_clean.parquet": oil_clean,
        "holidays_clean.parquet": holidays_clean,
        "store_holidays_clean.parquet": store_holidays,
        "transactions_clean.parquet": transactions_clean,
        "sample_submission_clean.parquet": sample_submission_clean,
        "train_prepared.parquet": train_prepared,
        "test_prepared.parquet": test_prepared,
    }

    print(f"4. Saving {len(outputs)} cleaned datasets to {processed_dir}...")
    shapes: Dict[str, Tuple[int, int]] = {}
    for filename, df in outputs.items():
        out_path = processed_dir / filename
        df.to_parquet(out_path, index=False)
        shapes[filename] = df.shape
        print(f"   - Saved {filename:<32} shape={df.shape} missing={int(df.isna().sum().sum())}")

    print("Stage 3 preprocessing complete!")
    return shapes


if __name__ == "__main__":
    run_preprocessing()
