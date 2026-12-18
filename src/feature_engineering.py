"""
Stage 6: Feature Engineering Module.

Transforms cleaned Stage 3 datasets into time-series ML features while
strictly preventing data leakage:
1. Date/calendar features (year, month, day, weekday, weekend, payday, etc.)
2. Store & product family categorical encodings (fitted on training data only)
3. Promotion, holiday, and oil rolling features (known at prediction time)
4. Historical sales lag features (7, 14, 28 days + 16-day horizon-safe lag)
5. Strictly causal rolling averages/std using past sales only
6. Chronological train / validation / test split (last 16 days of train = valid)

Notice: Ground-truth sales inside the validation window are masked to NaN
before computing lags/rolling features so validation features NEVER peek at
validation answers. In Stages 7-9, recursive forecasting fills short-horizon
lags step by step using prior predictions.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR

# Chronological validation horizon: 16 days (matches Kaggle test.csv horizon)
VALID_HORIZON_DAYS = 16
# Warm-up days dropped from start of train so lag-16 + 28-day rolling window is full
WARMUP_DAYS = 43


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create calendar and seasonality features from the `date` column."""
    out = df.copy()
    dt = out["date"].dt
    out["year"] = dt.year.astype("int16")
    out["month"] = dt.month.astype("int8")
    out["day"] = dt.day.astype("int8")
    out["day_of_week"] = dt.day_of_week.astype("int8")  # 0=Monday .. 6=Sunday
    out["is_weekend"] = (out["day_of_week"] >= 5).astype("int8")
    out["day_of_year"] = dt.day_of_year.astype("int16")
    out["week_of_year"] = dt.isocalendar().week.astype("int16")
    out["quarter"] = dt.quarter.astype("int8")
    out["is_month_start"] = dt.is_month_start.astype("int8")
    out["is_month_end"] = dt.is_month_end.astype("int8")
    # Public/private salaries in Ecuador are commonly paid on the 15th & month-end
    out["is_payday"] = ((out["day"] == 15) | (out["is_month_end"] == 1)).astype("int8")
    return out


def fit_category_mappings(train_df: pd.DataFrame) -> Dict[str, Dict[str, int]]:
    """
    Build deterministic alphabetical integer mappings from training data only.
    Using sorted category names avoids any target leakage.
    """
    mappings: Dict[str, Dict[str, int]] = {}
    for col in ["family", "type", "city", "state"]:
        categories = sorted(train_df[col].astype(str).unique())
        mappings[col] = {val: idx for idx, val in enumerate(categories)}
    return mappings


def apply_category_mappings(
    df: pd.DataFrame, mappings: Dict[str, Dict[str, int]]
) -> pd.DataFrame:
    """Encode store & product family categorical columns using fitted mappings."""
    out = df.copy()
    out["family_code"] = out["family"].astype(str).map(mappings["family"]).fillna(-1).astype("int16")
    out["store_type_code"] = out["type"].astype(str).map(mappings["type"]).fillna(-1).astype("int8")
    out["city_code"] = out["city"].astype(str).map(mappings["city"]).fillna(-1).astype("int16")
    out["state_code"] = out["state"].astype(str).map(mappings["state"]).fillna(-1).astype("int16")
    return out


def add_promotion_holiday_oil_features(
    combined_df: pd.DataFrame, oil_clean: pd.DataFrame
) -> pd.DataFrame:
    """
    Add promotion, holiday, and oil-trend features.

    All inputs here (`onpromotion`, `is_holiday`, `dcoilwtico`) are scheduled or
    observed without touching target `sales`, so there is zero target leakage.
    """
    out = combined_df.sort_values(["store_nbr", "family", "date"]).copy()

    # Promotion features
    out["onpromotion_log1p"] = np.log1p(out["onpromotion"]).astype("float32")
    out["has_promotion"] = (out["onpromotion"] > 0).astype("int8")
    out["onpromotion_roll_mean_7"] = (
        out.groupby(["store_nbr", "family"], sort=False)["onpromotion"]
        .rolling(window=7, min_periods=1)
        .mean()
        .reset_index(level=[0, 1], drop=True)
        .astype("float32")
    )

    # Holiday + weekend interaction
    out["is_holiday_or_weekend"] = (
        (out["is_holiday"] == 1) | (out["is_weekend"] == 1)
    ).astype("int8")

    # Oil rolling averages computed chronologically on daily oil prices
    oil = oil_clean.sort_values("date").copy()
    oil["oil_roll_mean_7"] = oil["dcoilwtico"].rolling(window=7, min_periods=1).mean().astype("float32")
    oil["oil_roll_mean_28"] = oil["dcoilwtico"].rolling(window=28, min_periods=1).mean().astype("float32")
    oil_features = oil[["date", "oil_roll_mean_7", "oil_roll_mean_28"]]

    out = out.merge(oil_features, on="date", how="left")
    out["dcoilwtico"] = out["dcoilwtico"].astype("float32")
    return out


def add_historical_sales_features(
    df_with_masked_target: pd.DataFrame,
    sales_col: str = "_causal_sales",
) -> pd.DataFrame:
    """
    Create lag and rolling features using ONLY historical sales strictly before day t.

    Note: `sales_col` must already have future/validation/test sales set to NaN
    so no future values leak into lags or rolling windows.
    """
    out = df_with_masked_target.sort_values(["store_nbr", "family", "date"]).copy()
    grouped = out.groupby(["store_nbr", "family"], sort=False)[sales_col]

    # Exact sales lags requested (7, 14, 28 days) + 16-day horizon-safe lag
    out["sales_lag_7"] = grouped.shift(7).astype("float32")
    out["sales_lag_14"] = grouped.shift(14).astype("float32")
    out["sales_lag_16"] = grouped.shift(16).astype("float32")
    out["sales_lag_28"] = grouped.shift(28).astype("float32")

    # Strictly causal shifted sales (t-1 and t-16) for rolling statistics
    out["_s_lag1"] = grouped.shift(1)
    out["_s_lag16"] = grouped.shift(16)

    g_lag1 = out.groupby(["store_nbr", "family"], sort=False)["_s_lag1"]
    out["sales_roll_mean_7"] = (
        g_lag1.rolling(window=7, min_periods=7).mean().reset_index(level=[0, 1], drop=True).astype("float32")
    )
    out["sales_roll_mean_14"] = (
        g_lag1.rolling(window=14, min_periods=14).mean().reset_index(level=[0, 1], drop=True).astype("float32")
    )
    out["sales_roll_mean_28"] = (
        g_lag1.rolling(window=28, min_periods=28).mean().reset_index(level=[0, 1], drop=True).astype("float32")
    )
    out["sales_roll_std_7"] = (
        g_lag1.rolling(window=7, min_periods=7).std().reset_index(level=[0, 1], drop=True).astype("float32")
    )

    # Horizon-safe rolling means known at cutoff day for all 16 forecast days
    g_lag16 = out.groupby(["store_nbr", "family"], sort=False)["_s_lag16"]
    out["sales_roll_mean_7_lag16"] = (
        g_lag16.rolling(window=7, min_periods=7).mean().reset_index(level=[0, 1], drop=True).astype("float32")
    )
    out["sales_roll_mean_28_lag16"] = (
        g_lag16.rolling(window=28, min_periods=28).mean().reset_index(level=[0, 1], drop=True).astype("float32")
    )

    return out.drop(columns=["_s_lag1", "_s_lag16"])


def get_feature_columns() -> List[str]:
    """Return the exact ordered list of numeric model feature columns."""
    return [
        # Store & product family features
        "store_nbr",
        "cluster",
        "family_code",
        "store_type_code",
        "city_code",
        "state_code",
        # Date & seasonality features
        "year",
        "month",
        "day",
        "day_of_week",
        "is_weekend",
        "day_of_year",
        "week_of_year",
        "quarter",
        "is_month_start",
        "is_month_end",
        "is_payday",
        # Promotion, holiday, and oil features
        "onpromotion",
        "onpromotion_log1p",
        "has_promotion",
        "onpromotion_roll_mean_7",
        "is_holiday",
        "is_national_holiday",
        "is_regional_holiday",
        "is_local_holiday",
        "is_event",
        "is_work_day",
        "is_holiday_or_weekend",
        "dcoilwtico",
        "oil_roll_mean_7",
        "oil_roll_mean_28",
        # Historical sales lag & rolling features (strictly causal)
        "sales_lag_7",
        "sales_lag_14",
        "sales_lag_16",
        "sales_lag_28",
        "sales_roll_mean_7",
        "sales_roll_mean_14",
        "sales_roll_mean_28",
        "sales_roll_std_7",
        "sales_roll_mean_7_lag16",
        "sales_roll_mean_28_lag16",
    ]


def build_feature_datasets(
    train_prepared: pd.DataFrame,
    test_prepared: pd.DataFrame,
    oil_clean: pd.DataFrame,
    valid_horizon_days: int = VALID_HORIZON_DAYS,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """
    Build leak-free `train_features`, `valid_features`, and `test_features`.

    Time-based validation split:
    - `train_split`: all dates up to (max_train_date - valid_horizon_days)
    - `valid_split`: final `valid_horizon_days` (16 days) of train_prepared
    - `test`: 16 days immediately following train_prepared

    To guarantee ZERO leakage:
    - When building `train_features` + `valid_features`, `valid_split` sales
      are masked to NaN before computing lag/rolling features.
    - When building `test_features`, full `train_prepared` is history and
      `test` sales are NaN.
    """
    max_train_date = train_prepared["date"].max()
    valid_start_date = max_train_date - pd.Timedelta(days=valid_horizon_days - 1)
    cutoff_date = valid_start_date - pd.Timedelta(days=1)

    train_split = train_prepared[train_prepared["date"] <= cutoff_date].copy()
    valid_split = train_prepared[train_prepared["date"] >= valid_start_date].copy()

    # Fit category mappings on training split only
    mappings = fit_category_mappings(train_split)

    # 1) Build train + valid together with valid sales masked to NaN for causal lags
    train_split["_causal_sales"] = train_split["sales"]
    valid_split["_causal_sales"] = np.nan  # strictly hide validation answers!
    tv_combined = pd.concat([train_split, valid_split], ignore_index=True)

    tv_combined = add_date_features(tv_combined)
    tv_combined = apply_category_mappings(tv_combined, mappings)
    tv_combined = add_promotion_holiday_oil_features(tv_combined, oil_clean)
    tv_combined = add_historical_sales_features(tv_combined, sales_col="_causal_sales")
    tv_combined = tv_combined.drop(columns=["_causal_sales"])

    warmup_cutoff = tv_combined["date"].min() + pd.Timedelta(days=WARMUP_DAYS)
    train_features = (
        tv_combined[(tv_combined["date"] <= cutoff_date) & (tv_combined["date"] >= warmup_cutoff)]
        .sort_values(["date", "store_nbr", "family"])
        .reset_index(drop=True)
    )
    valid_features = (
        tv_combined[tv_combined["date"] >= valid_start_date]
        .sort_values(["date", "store_nbr", "family"])
        .reset_index(drop=True)
    )

    # 2) Build test features using recent tail of full train_prepared as causal history
    # Keep last 60 days of train_prepared so lag-28 + 28-day rolling windows are exact & fast
    history_tail_start = max_train_date - pd.Timedelta(days=60)
    history_tail = train_prepared[train_prepared["date"] >= history_tail_start].copy()
    history_tail["_causal_sales"] = history_tail["sales"]

    test_copy = test_prepared.copy()
    test_copy["sales"] = np.nan
    test_copy["_causal_sales"] = np.nan

    tt_combined = pd.concat([history_tail, test_copy], ignore_index=True)
    tt_combined = add_date_features(tt_combined)
    tt_combined = apply_category_mappings(tt_combined, mappings)
    tt_combined = add_promotion_holiday_oil_features(tt_combined, oil_clean)
    tt_combined = add_historical_sales_features(tt_combined, sales_col="_causal_sales")
    tt_combined = tt_combined.drop(columns=["_causal_sales"])

    test_features = (
        tt_combined[tt_combined["date"] >= test_prepared["date"].min()]
        .sort_values(["date", "store_nbr", "family"])
        .reset_index(drop=True)
    )

    return train_features, valid_features, test_features, valid_start_date


def write_feature_documentation(
    train_features: pd.DataFrame,
    valid_features: pd.DataFrame,
    test_features: pd.DataFrame,
    valid_start_date: pd.Timestamp,
    out_path: Path = REPORTS_DIR / "feature_documentation.md",
) -> None:
    """Save a beginner-friendly documentation table of all engineered features."""
    feature_descriptions = {
        "store_nbr": "Store ID number (1 to 54).",
        "cluster": "Store similarity cluster ID from stores.csv.",
        "family_code": "Integer code for product family (fit alphabetically on train split).",
        "store_type_code": "Integer code for store type A-E.",
        "city_code": "Integer code for store city.",
        "state_code": "Integer code for store state.",
        "year": "Calendar year.",
        "month": "Month number (1-12).",
        "day": "Day of month (1-31).",
        "day_of_week": "Day of week (0=Monday .. 6=Sunday).",
        "is_weekend": "1 if Saturday or Sunday, else 0.",
        "day_of_year": "Day number within the year (1-366).",
        "week_of_year": "ISO week number (1-53).",
        "quarter": "Calendar quarter (1-4).",
        "is_month_start": "1 on the 1st of the month, else 0.",
        "is_month_end": "1 on the last day of the month, else 0.",
        "is_payday": "1 on the 15th or last day of the month (common paydays in Ecuador).",
        "onpromotion": "Number of items on promotion in this store-family on this date.",
        "onpromotion_log1p": "Log-scaled promotion count: log(1 + onpromotion).",
        "has_promotion": "1 if onpromotion > 0, else 0.",
        "onpromotion_roll_mean_7": "7-day rolling average of scheduled promotion count.",
        "is_holiday": "1 if an active national, regional, or local holiday applies to this store.",
        "is_national_holiday": "1 if a national holiday applies.",
        "is_regional_holiday": "1 if a regional holiday matches the store state.",
        "is_local_holiday": "1 if a local holiday matches the store city.",
        "is_event": "1 if a special event applies on this date.",
        "is_work_day": "1 if a Saturday makeup workday.",
        "is_holiday_or_weekend": "1 if either an active holiday or weekend.",
        "dcoilwtico": "Daily WTI crude oil price (forward-filled across weekends).",
        "oil_roll_mean_7": "7-day trailing rolling average of oil price.",
        "oil_roll_mean_28": "28-day trailing rolling average of oil price.",
        "sales_lag_7": "Sales 7 days earlier (known for days 1-7 of horizon; filled recursively for days 8-16).",
        "sales_lag_14": "Sales 14 days earlier (known for days 1-14 of horizon; filled recursively for days 15-16).",
        "sales_lag_16": "Sales 16 days earlier (always known at cutoff for a 16-day forecast!).",
        "sales_lag_28": "Sales 28 days earlier (always known at cutoff for a 16-day forecast!).",
        "sales_roll_mean_7": "Rolling mean of the 7 prior days (t-7 to t-1; filled recursively during forecast).",
        "sales_roll_mean_14": "Rolling mean of the 14 prior days (t-14 to t-1; filled recursively during forecast).",
        "sales_roll_mean_28": "Rolling mean of the 28 prior days (t-28 to t-1; filled recursively during forecast).",
        "sales_roll_std_7": "Rolling standard deviation of the 7 prior days (t-7 to t-1).",
        "sales_roll_mean_7_lag16": "7-day rolling sales mean known 16 days before t (100% cutoff-safe).",
        "sales_roll_mean_28_lag16": "28-day rolling sales mean known 16 days before t (100% cutoff-safe).",
    }

    rows = "\n".join(
        f"| `{col}` | `{train_features[col].dtype}` | {feature_descriptions[col]} |"
        for col in get_feature_columns()
    )

    doc = f"""# Stage 6: Feature Engineering Documentation

## Time-Based Validation Split (Zero Data Leakage)
- **Training set (`train_features.parquet`):** `{train_features['date'].min().date()}` to `{train_features['date'].max().date()}` (`{len(train_features):,}` rows, `{int(train_features[get_feature_columns()].isna().sum().sum())}` missing feature values)
- **Validation set (`valid_features.parquet`):** `{valid_start_date.date()}` to `{valid_features['date'].max().date()}` (`{len(valid_features):,}` rows — 16 days matching Kaggle's test horizon)
- **Test set (`test_features.parquet`):** `{test_features['date'].min().date()}` to `{test_features['date'].max().date()}` (`{len(test_features):,}` rows — 16 future days)

## Leakage Prevention Rules Applied
1. **Chronological Split:** Never random-shuffled; validation is strictly after training.
2. **Masked Validation & Test Targets:** `valid` and `test` sales are masked to `NaN` before computing any lag or rolling feature, so validation features cannot peek at validation answers.
3. **Cutoff-Safe Lag & Rolling Features:** `sales_lag_16`, `sales_lag_28`, `sales_roll_mean_7_lag16`, and `sales_roll_mean_28_lag16` are 100% populated from past history for all 16 forecast days. Short-horizon features (`sales_lag_7`, `sales_lag_14`, `sales_roll_mean_7/14/28`, `sales_roll_std_7`) are intentionally `NaN` beyond their cutoff horizon in the static validation/test files and populated day-by-day recursively in Stages 7–9.
4. **No Future Transactions:** `transactions.csv` stops at `2017-08-15` and is excluded from model features.

## Engineered Feature Dictionary ({len(get_feature_columns())} Features)

| Feature Name | Data Type | Simple Explanation |
| :--- | :--- | :--- |
{rows}
"""
    out_path.write_text(doc, encoding="utf-8")


def run_feature_engineering(
    processed_dir: Path = PROCESSED_DATA_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Load Stage 3 prepared datasets, build features, save outputs, and document them."""
    print("1. Loading prepared datasets from data/processed/...")
    train_prepared = pd.read_parquet(processed_dir / "train_prepared.parquet")
    test_prepared = pd.read_parquet(processed_dir / "test_prepared.parquet")
    oil_clean = pd.read_parquet(processed_dir / "oil_clean.parquet")

    print("2. Building leak-free train, validation, and test feature datasets...")
    train_features, valid_features, test_features, valid_start_date = build_feature_datasets(
        train_prepared=train_prepared,
        test_prepared=test_prepared,
        oil_clean=oil_clean,
    )

    feature_cols = get_feature_columns()
    print(f"   Engineered {len(feature_cols)} model features.")
    print(f"   - train_features: {train_features.shape} ({train_features['date'].min().date()} to {train_features['date'].max().date()}) | feature NaNs={int(train_features[feature_cols].isna().sum().sum())}")
    print(f"   - valid_features: {valid_features.shape} ({valid_features['date'].min().date()} to {valid_features['date'].max().date()})")
    print(f"   - test_features : {test_features.shape} ({test_features['date'].min().date()} to {test_features['date'].max().date()})")

    print("3. Saving engineered datasets to data/processed/...")
    train_features.to_parquet(processed_dir / "train_features.parquet", index=False)
    valid_features.to_parquet(processed_dir / "valid_features.parquet", index=False)
    test_features.to_parquet(processed_dir / "test_features.parquet", index=False)

    print("4. Writing feature documentation to reports/feature_documentation.md...")
    write_feature_documentation(
        train_features=train_features,
        valid_features=valid_features,
        test_features=test_features,
        valid_start_date=valid_start_date,
        out_path=reports_dir / "feature_documentation.md",
    )
    print("Stage 6 feature engineering complete!")


if __name__ == "__main__":
    run_feature_engineering()
