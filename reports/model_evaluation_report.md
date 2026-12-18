# Stage 8: Model Evaluation Report

**Validation Period:** `2017-07-31` to `2017-08-15` (`16` days, `28,512` store-family-day predictions, strictly leakage-free recursive forecasting)  
**Selected Best Model for Stage 9:** **HistGradientBoosting**

---

## 1. Overall Model Comparison

| Model | RMSLE | MAE | RMSE | Mean Bias (Pred - Actual) | Overpredict % | Underpredict % | Total Volume Diff % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HistGradientBoosting** | 0.4151 | 73.87 | 252.02 | +19.64 | 58.5% | 41.5% | +4.20% |
| **Decision Tree** | 0.4583 | 81.71 | 287.32 | +10.42 | 54.6% | 45.3% | +2.23% |
| **Random Forest** | 0.4723 | 74.18 | 256.08 | +10.06 | 55.7% | 44.3% | +2.15% |
| **Baseline (Lag-28)** | 0.6274 | 82.87 | 311.25 | +6.48 | 43.9% | 41.3% | +1.39% |

**Why RMSLE, MAE, and RMSE together?**
- **RMSLE (`0.4151`):** Measures relative/percentage error on a log scale—crucial here because sales range from `0` to over `124,000`.
- **MAE (`73.87` units):** Average unit miss per store-family-day row.
- **RMSE (`252.02` units):** Penalizes occasional large spikes much more heavily than MAE.

---

## 2. Strengths & Weaknesses of Each Model

1. **HistGradientBoosting *(Selected Winner — Best RMSLE `0.4151`, MAE `73.87`, RMSE `252.02`)***
   - **Strengths:** Builds trees sequentially to fix earlier residual errors; captures complex interactions between weekday, promotions, store type, and recent sales trends; achieved the best score across every single metric and kept total 16-day volume within `+4.20%` of actuals.
   - **Weaknesses:** Takes longer to train (`~18 minutes` on 2.89M rows) and overpredicts slightly overall (`mean bias = +19.64`, `+4.20%` total volume), especially during the mid-August holiday weekend (Days 12–14).

2. **Random Forest *(2nd on MAE `74.18` & RMSE `256.08`, 3rd on RMSLE `0.4723`)***
   - **Strengths:** Averaging 40 trees makes predictions stable and cuts large high-volume errors (`RMSE` much better than a single Decision Tree).
   - **Weaknesses:** Because each tree was subsampled to `max_samples=250,000` for runtime efficiency, it smoothed low-volume/zero-sales predictions slightly worse than Decision Tree/HistGradientBoosting (`RMSLE 0.4723`).

3. **Decision Tree *(2nd on RMSLE `0.4583`, 3rd on MAE `81.71` & RMSE `287.32`)***
   - **Strengths:** Fast to train (`~82s`) and easy to understand; saw all 2.89M rows directly so its log-scale splits worked fairly well on low/medium items.
   - **Weaknesses:** A single tree cannot average out variance, leading to noticeably higher MAE and RMSE on high-volume staples.

4. **Baseline (`Lag-28` Seasonal Naive — RMSLE `0.6274`, MAE `82.87`, RMSE `311.25`)**
   - **Strengths:** Zero training cost and respects weekly seasonality (same day 4 weeks ago).
   - **Weaknesses:** Completely ignores promotions, holidays, recent trend shifts, and zeros out/spikes unpredictably.

---

## 3. Store & Product Family Error Breakdown (HistGradientBoosting)

- **By Store:**
  - Highest MAE: **Store 46 (Quito, Type A)** with `MAE = 160.31` (because its average row sales are huge: `865.1` units!).
  - Lowest MAE: **Store 35 (Playas, Type C)** with `MAE = 29.19`.
  - Highest RMSLE: **Store 50 (Ambato, Type A)** with `RMSLE = 0.5684`.
- **By Product Family:**
  - Highest MAE: **`BEVERAGES`** (`MAE = 598.71`, avg sales `3478.5`).
  - Highest RMSLE: **`SCHOOL AND OFFICE SUPPLIES`** (`RMSLE = 0.8267`, zero rate `48.4%`).
  - Lowest RMSLE: **`PRODUCE`** (`RMSLE = 0.1547`).

---

## 4. 16-Day Recursive Horizon Stability (HistGradientBoosting)
- **Day 1 (`2017-07-31`) RMSLE:** `0.3973`
- **Day 16 (`2017-08-15`) RMSLE:** `0.4257`
- **Lowest error day:** Day `6` (`2017-08-05`, `RMSLE = 0.3881`)
- **Highest error day:** Day `13` (`2017-08-12`, `RMSLE = 0.4376`)
- Because `sales_lag_16`, `sales_lag_28`, and `sales_roll_mean_*_lag16` stay anchored to real history across all 16 days, HistGradientBoosting stays remarkably stable across the 2-week horizon instead of drifting wildly!

---

## 5. Overprediction vs Underprediction & Consistency Across Sales Levels (HistGradientBoosting)

| Sales Tier | Rows (%) | RMSLE | MAE | RMSE | Mean Bias (Pred - Actual) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Zero (0) | 4,156 (14.6%) | 0.4460 | 0.48 | 1.08 | +0.48 |
| Very Low (0-10] | 6,288 (22.1%) | 0.5226 | 2.35 | 3.70 | +0.39 |
| Low-Med (10-100] | 7,111 (24.9%) | 0.4341 | 10.43 | 15.83 | -0.15 |
| High (100-1,000] | 7,702 (27.0%) | 0.3356 | 65.50 | 116.46 | +23.85 |
| Very High (>1,000) | 3,255 (11.4%) | 0.2224 | 464.16 | 723.65 | +114.57 |

**Key Pattern:**
- Across `Zero (0)` (`+0.48`) and `Very Low (0–10]` (`+0.39`), HistGradientBoosting slightly overpredicts because `log1p` regression outputs small positive values (e.g., `0.02` or `1.5`) instead of exact `0.0`.
- `Low-Med (10–100]` is virtually unbiased (`mean bias = -0.15`).
- On `High (100–1,000]` (`+23.85`) and `Very High (> 1,000)` (`+114.57`), HistGradientBoosting achieves its **lowest relative/RMSLE error (`0.3356` and `0.2224`)**, though unit bias turns positive mainly because the model expected higher sales on Days 12–14 (`2017-08-11` to `2017-08-13`, a holiday weekend in Ecuador) than actually occurred.

---

## 6. Saved Evaluation Artifacts
- **Charts (`reports/figures/`):** `eval_01_actual_vs_predicted.png` through `eval_06_sales_level_consistency.png`
- **Tables (`reports/`):** `eval_metrics_summary.csv`, `eval_daily_totals.csv`, `eval_horizon_errors.csv`, `eval_store_errors.csv`, `eval_family_errors.csv`, `eval_sales_tier_errors.csv`
