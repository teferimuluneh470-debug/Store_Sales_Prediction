# Stage 6: Feature Engineering Documentation

## Time-Based Validation Split (Zero Data Leakage)
- **Training set (`train_features.parquet`):** `2013-02-13` to `2017-07-30` (`2,895,750` rows, `0` missing feature values)
- **Validation set (`valid_features.parquet`):** `2017-07-31` to `2017-08-15` (`28,512` rows — 16 days matching Kaggle's test horizon)
- **Test set (`test_features.parquet`):** `2017-08-16` to `2017-08-31` (`28,512` rows — 16 future days)

## Leakage Prevention Rules Applied
1. **Chronological Split:** Never random-shuffled; validation is strictly after training.
2. **Masked Validation & Test Targets:** `valid` and `test` sales are masked to `NaN` before computing any lag or rolling feature, so validation features cannot peek at validation answers.
3. **Cutoff-Safe Lag & Rolling Features:** `sales_lag_16`, `sales_lag_28`, `sales_roll_mean_7_lag16`, and `sales_roll_mean_28_lag16` are 100% populated from past history for all 16 forecast days. Short-horizon features (`sales_lag_7`, `sales_lag_14`, `sales_roll_mean_7/14/28`, `sales_roll_std_7`) are intentionally `NaN` beyond their cutoff horizon in the static validation/test files and populated day-by-day recursively in Stages 7–9.
4. **No Future Transactions:** `transactions.csv` stops at `2017-08-15` and is excluded from model features.

## Engineered Feature Dictionary (41 Features)

| Feature Name | Data Type | Simple Explanation |
| :--- | :--- | :--- |
| `store_nbr` | `int16` | Store ID number (1 to 54). |
| `cluster` | `int16` | Store similarity cluster ID from stores.csv. |
| `family_code` | `int16` | Integer code for product family (fit alphabetically on train split). |
| `store_type_code` | `int8` | Integer code for store type A-E. |
| `city_code` | `int16` | Integer code for store city. |
| `state_code` | `int16` | Integer code for store state. |
| `year` | `int16` | Calendar year. |
| `month` | `int8` | Month number (1-12). |
| `day` | `int8` | Day of month (1-31). |
| `day_of_week` | `int8` | Day of week (0=Monday .. 6=Sunday). |
| `is_weekend` | `int8` | 1 if Saturday or Sunday, else 0. |
| `day_of_year` | `int16` | Day number within the year (1-366). |
| `week_of_year` | `int16` | ISO week number (1-53). |
| `quarter` | `int8` | Calendar quarter (1-4). |
| `is_month_start` | `int8` | 1 on the 1st of the month, else 0. |
| `is_month_end` | `int8` | 1 on the last day of the month, else 0. |
| `is_payday` | `int8` | 1 on the 15th or last day of the month (common paydays in Ecuador). |
| `onpromotion` | `int32` | Number of items on promotion in this store-family on this date. |
| `onpromotion_log1p` | `float32` | Log-scaled promotion count: log(1 + onpromotion). |
| `has_promotion` | `int8` | 1 if onpromotion > 0, else 0. |
| `onpromotion_roll_mean_7` | `float32` | 7-day rolling average of scheduled promotion count. |
| `is_holiday` | `int8` | 1 if an active national, regional, or local holiday applies to this store. |
| `is_national_holiday` | `int8` | 1 if a national holiday applies. |
| `is_regional_holiday` | `int8` | 1 if a regional holiday matches the store state. |
| `is_local_holiday` | `int8` | 1 if a local holiday matches the store city. |
| `is_event` | `int8` | 1 if a special event applies on this date. |
| `is_work_day` | `int8` | 1 if a Saturday makeup workday. |
| `is_holiday_or_weekend` | `int8` | 1 if either an active holiday or weekend. |
| `dcoilwtico` | `float32` | Daily WTI crude oil price (forward-filled across weekends). |
| `oil_roll_mean_7` | `float32` | 7-day trailing rolling average of oil price. |
| `oil_roll_mean_28` | `float32` | 28-day trailing rolling average of oil price. |
| `sales_lag_7` | `float32` | Sales 7 days earlier (known for days 1-7 of horizon; filled recursively for days 8-16). |
| `sales_lag_14` | `float32` | Sales 14 days earlier (known for days 1-14 of horizon; filled recursively for days 15-16). |
| `sales_lag_16` | `float32` | Sales 16 days earlier (always known at cutoff for a 16-day forecast!). |
| `sales_lag_28` | `float32` | Sales 28 days earlier (always known at cutoff for a 16-day forecast!). |
| `sales_roll_mean_7` | `float32` | Rolling mean of the 7 prior days (t-7 to t-1; filled recursively during forecast). |
| `sales_roll_mean_14` | `float32` | Rolling mean of the 14 prior days (t-14 to t-1; filled recursively during forecast). |
| `sales_roll_mean_28` | `float32` | Rolling mean of the 28 prior days (t-28 to t-1; filled recursively during forecast). |
| `sales_roll_std_7` | `float32` | Rolling standard deviation of the 7 prior days (t-7 to t-1). |
| `sales_roll_mean_7_lag16` | `float32` | 7-day rolling sales mean known 16 days before t (100% cutoff-safe). |
| `sales_roll_mean_28_lag16` | `float32` | 28-day rolling sales mean known 16 days before t (100% cutoff-safe). |
