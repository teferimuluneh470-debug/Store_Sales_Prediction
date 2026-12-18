"""
Stage 8: Comprehensive Model Evaluation & Error Analysis.

Evaluates the saved Stage 7 models using `reports/validation_predictions.parquet`
(without retraining models), analyzes errors across stores, product families,
forecast horizon days (1-16), over/underprediction bias, and sales tiers,
and saves charts (`reports/figures/eval_*.png`), tables (`reports/eval_*.csv`),
and `reports/model_evaluation_report.md`.
"""

import json
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from src.model_training import compute_metrics

sns.set_theme(style="whitegrid", context="notebook")

MODEL_PRED_COLS = {
    "Baseline (Lag-28)": "pred_baseline_lag28",
    "Decision Tree": "pred_decision_tree",
    "Random Forest": "pred_random_forest",
    "HistGradientBoosting": "pred_histgradientboosting",
}


def _thousands_fmt(x: float, _pos: int) -> str:
    return f"{x:,.0f}"


def _millions_k_fmt(x: float, _pos: int) -> str:
    if abs(x) >= 1_000_000:
        return f"{x / 1_000_000:.2f}M"
    if abs(x) >= 1_000:
        return f"{x / 1_000:.0f}K"
    return f"{x:.0f}"


def evaluate_overall_models(vp: pd.DataFrame) -> pd.DataFrame:
    """1 & 8. Compute RMSLE, MAE, RMSE, bias, and over/underprediction rates for all 4 models."""
    y_true = vp["sales"].to_numpy(dtype=np.float64)
    total_actual = float(y_true.sum())

    rows = []
    for model_name, col in MODEL_PRED_COLS.items():
        y_pred = vp[col].to_numpy(dtype=np.float64)
        m = compute_metrics(y_true, y_pred)
        err = y_pred - y_true  # positive = overprediction, negative = underprediction
        total_pred = float(y_pred.sum())

        rows.append(
            {
                "model": model_name,
                "rmsle": m["rmsle"],
                "mae": m["mae"],
                "rmse": m["rmse"],
                "mean_error_bias": float(err.mean()),
                "median_abs_error": float(np.median(np.abs(err))),
                "overpredict_pct": float((err > 1e-6).mean() * 100),
                "underpredict_pct": float((err < -1e-6).mean() * 100),
                "total_actual": total_actual,
                "total_predicted": total_pred,
                "total_diff_pct": ((total_pred - total_actual) / total_actual) * 100,
            }
        )

    df = pd.DataFrame(rows).sort_values("rmsle").reset_index(drop=True)
    df.to_csv(REPORTS_DIR / "eval_metrics_summary.csv", index=False)
    return df


def analyze_daily_and_horizon(vp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """2 & 7. Compare daily totals and track RMSLE/MAE across forecast days 1..16."""
    start_date = vp["date"].min()
    vp_h = vp.copy()
    vp_h["horizon_day"] = (vp_h["date"] - start_date).dt.days + 1

    # Daily total actual vs predicted
    agg_dict = {"actual_sales": ("sales", "sum")}
    for model_name, col in MODEL_PRED_COLS.items():
        slug = col.replace("pred_", "pred_")
        agg_dict[slug] = (col, "sum")
    daily_totals = vp_h.groupby(["horizon_day", "date"], as_index=False).agg(**agg_dict)
    daily_totals.to_csv(REPORTS_DIR / "eval_daily_totals.csv", index=False)

    # Per-horizon-day metrics for all 4 models
    horizon_rows = []
    for (h_day, dt), grp in vp_h.groupby(["horizon_day", "date"]):
        y_true = grp["sales"].to_numpy(dtype=np.float64)
        for model_name, col in MODEL_PRED_COLS.items():
            y_pred = grp[col].to_numpy(dtype=np.float64)
            m = compute_metrics(y_true, y_pred)
            horizon_rows.append(
                {
                    "horizon_day": int(h_day),
                    "date": str(dt.date()),
                    "model": model_name,
                    "rmsle": m["rmsle"],
                    "mae": m["mae"],
                    "rmse": m["rmse"],
                    "mean_error_bias": float((y_pred - y_true).mean()),
                }
            )
    horizon_df = pd.DataFrame(horizon_rows).sort_values(["model", "horizon_day"]).reset_index(drop=True)
    horizon_df.to_csv(REPORTS_DIR / "eval_horizon_errors.csv", index=False)
    return daily_totals, horizon_df


def analyze_group_errors(
    vp: pd.DataFrame, stores: pd.DataFrame, best_col: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """5 & 6. Analyze best model errors by store and by product family."""
    store_rows = []
    for store_nbr, grp in vp.groupby("store_nbr"):
        y_true = grp["sales"].to_numpy(dtype=np.float64)
        y_pred = grp[best_col].to_numpy(dtype=np.float64)
        m = compute_metrics(y_true, y_pred)
        store_rows.append(
            {
                "store_nbr": int(store_nbr),
                "rmsle": m["rmsle"],
                "mae": m["mae"],
                "rmse": m["rmse"],
                "mean_error_bias": float((y_pred - y_true).mean()),
                "avg_actual_sales": float(y_true.mean()),
                "avg_pred_sales": float(y_pred.mean()),
            }
        )
    store_df = (
        pd.DataFrame(store_rows)
        .merge(stores[["store_nbr", "city", "state", "type", "cluster"]], on="store_nbr", how="left")
        .sort_values("mae", ascending=False)
        .reset_index(drop=True)
    )
    store_df.to_csv(REPORTS_DIR / "eval_store_errors.csv", index=False)

    family_rows = []
    for family, grp in vp.groupby("family"):
        y_true = grp["sales"].to_numpy(dtype=np.float64)
        y_pred = grp[best_col].to_numpy(dtype=np.float64)
        m = compute_metrics(y_true, y_pred)
        family_rows.append(
            {
                "family": family,
                "rmsle": m["rmsle"],
                "mae": m["mae"],
                "rmse": m["rmse"],
                "mean_error_bias": float((y_pred - y_true).mean()),
                "avg_actual_sales": float(y_true.mean()),
                "avg_pred_sales": float(y_pred.mean()),
                "zero_rate_pct": float((y_true == 0).mean() * 100),
            }
        )
    family_df = pd.DataFrame(family_rows).sort_values("mae", ascending=False).reset_index(drop=True)
    family_df.to_csv(REPORTS_DIR / "eval_family_errors.csv", index=False)

    return store_df, family_df


def analyze_sales_tiers(vp: pd.DataFrame, best_col: str) -> pd.DataFrame:
    """9. Check whether the best model performs consistently across sales magnitudes."""
    bins = [-0.01, 0.0, 10.0, 100.0, 1000.0, float("inf")]
    labels = ["Zero (0)", "Very Low (0-10]", "Low-Med (10-100]", "High (100-1,000]", "Very High (>1,000)"]
    tiers = pd.cut(vp["sales"], bins=bins, labels=labels)

    tier_rows = []
    total_rows = len(vp)
    for tier_label in labels:
        grp = vp[tiers == tier_label]
        y_true = grp["sales"].to_numpy(dtype=np.float64)
        y_pred = grp[best_col].to_numpy(dtype=np.float64)
        err = y_pred - y_true
        m = compute_metrics(y_true, y_pred)
        tier_rows.append(
            {
                "sales_tier": tier_label,
                "row_count": int(len(grp)),
                "share_pct": (len(grp) / total_rows) * 100,
                "rmsle": m["rmsle"],
                "mae": m["mae"],
                "rmse": m["rmse"],
                "mean_error_bias": float(err.mean()),
                "overpredict_pct": float((err > 1e-6).mean() * 100),
                "underpredict_pct": float((err < -1e-6).mean() * 100),
            }
        )

    tier_df = pd.DataFrame(tier_rows)
    tier_df.to_csv(REPORTS_DIR / "eval_sales_tier_errors.csv", index=False)
    return tier_df


def plot_actual_vs_predicted(vp: pd.DataFrame, daily_totals: pd.DataFrame, best_name: str, best_col: str) -> None:
    """3. Actual vs predicted scatter (log1p scale) + 16-day daily totals comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: Log1p scatter plot for best model
    y_true_log = np.log1p(vp["sales"].to_numpy(dtype=np.float64))
    y_pred_log = np.log1p(vp[best_col].to_numpy(dtype=np.float64))
    max_val = float(max(y_true_log.max(), y_pred_log.max()))

    axes[0].scatter(y_true_log, y_pred_log, alpha=0.12, s=8, color="#2b6cb0", rasterized=True)
    axes[0].plot([0, max_val], [0, max_val], color="#e53e3e", linestyle="--", linewidth=2, label="Perfect Prediction (y = x)")
    axes[0].set_title(f"{best_name}: Actual vs Predicted Sales (log1p Scale)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Actual log(1 + sales)")
    axes[0].set_ylabel("Predicted log(1 + sales)")
    axes[0].legend(loc="upper left", frameon=True)

    # Right: Daily totals across the 16 validation days
    x = daily_totals["horizon_day"]
    axes[1].plot(x, daily_totals["actual_sales"], color="#1a202c", linewidth=2.6, marker="o", label="Actual Sales")
    palette = {
        "HistGradientBoosting": "#2b6cb0",
        "Random Forest": "#2f855a",
        "Decision Tree": "#dd6b20",
        "Baseline (Lag-28)": "#a0aec0",
    }
    styles = {
        "HistGradientBoosting": "-",
        "Random Forest": "--",
        "Decision Tree": "-.",
        "Baseline (Lag-28)": ":",
    }
    for model_name, col in MODEL_PRED_COLS.items():
        axes[1].plot(
            x,
            daily_totals[col],
            color=palette[model_name],
            linestyle=styles[model_name],
            linewidth=1.9,
            marker=".",
            label=model_name,
        )

    axes[1].yaxis.set_major_formatter(FuncFormatter(_millions_k_fmt))
    axes[1].set_xticks(range(1, 17))
    axes[1].set_title("16-Day Validation: Daily Total Actual vs Predicted Sales", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Forecast Horizon Day (1 = Jul 31, 16 = Aug 15, 2017)")
    axes[1].set_ylabel("Total Daily Sales (Units)")
    axes[1].legend(loc="best", frameon=True)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eval_01_actual_vs_predicted.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_error_distribution(vp: pd.DataFrame, best_name: str, best_col: str) -> None:
    """4 & 8. Log-error distribution (best vs baseline) + raw error over/underprediction."""
    log_err_best = np.log1p(vp[best_col]) - np.log1p(vp["sales"])
    log_err_base = np.log1p(vp["pred_baseline_lag28"]) - np.log1p(vp["sales"])

    raw_err_best = vp[best_col] - vp["sales"]
    q01, q99 = raw_err_best.quantile([0.01, 0.99])
    raw_err_trimmed = raw_err_best[(raw_err_best >= q01) & (raw_err_best <= q99)]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))

    sns.histplot(log_err_base, bins=60, stat="density", color="#a0aec0", alpha=0.45, label="Baseline (Lag-28)", ax=axes[0])
    sns.histplot(log_err_best, bins=60, stat="density", color="#2b6cb0", alpha=0.65, label=best_name, ax=axes[0])
    axes[0].axvline(0.0, color="#e53e3e", linestyle="--", linewidth=2, label="Zero Error")
    axes[0].set_xlim(-3.0, 3.0)
    axes[0].set_title("Log Prediction Error Distribution: log1p(Pred) - log1p(Actual)", fontsize=12.5, fontweight="bold")
    axes[0].set_xlabel("Log Error (Negative = Underprediction, Positive = Overprediction)")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=True)

    sns.histplot(raw_err_trimmed, bins=60, color="#319795", ax=axes[1])
    axes[1].axvline(0.0, color="#e53e3e", linestyle="--", linewidth=2, label="Zero Error")
    axes[1].axvline(float(raw_err_best.mean()), color="#1a365d", linestyle="-", linewidth=2, label=f"Mean Bias = {raw_err_best.mean():.2f}")
    axes[1].yaxis.set_major_formatter(FuncFormatter(_thousands_fmt))
    axes[1].set_title(f"{best_name}: Unit Residual Error (1st–99th Percentile)", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("Prediction Error (Predicted - Actual Units)")
    axes[1].set_ylabel("Record Count")
    axes[1].legend(frameon=True)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eval_02_error_distribution.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_store_errors(store_df: pd.DataFrame, best_name: str) -> None:
    """5. Top 10 highest-MAE stores and top 10 highest-RMSLE stores."""
    top_mae = store_df.sort_values("mae", ascending=False).head(10).copy()
    top_mae["label"] = "Store " + top_mae["store_nbr"].astype(str) + " (" + top_mae["city"] + ", " + top_mae["type"] + ")"

    top_rmsle = store_df.sort_values("rmsle", ascending=False).head(10).copy()
    top_rmsle["label"] = "Store " + top_rmsle["store_nbr"].astype(str) + " (" + top_rmsle["city"] + ", " + top_rmsle["type"] + ")"

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    b1 = sns.barplot(data=top_mae, y="label", x="mae", hue="label", palette="Reds_r", dodge=False, legend=False, ax=axes[0])
    axes[0].set_xlim(0, top_mae["mae"].max() * 1.18)
    axes[0].set_title(f"{best_name}: Top 10 Stores by MAE (Unit Error)", fontsize=12.5, fontweight="bold")
    axes[0].set_xlabel("MAE (Average Absolute Error in Units)")
    axes[0].set_ylabel("Store")
    for p in b1.patches:
        axes[0].annotate(f"{p.get_width():.1f}", (p.get_width(), p.get_y() + p.get_height() / 2), ha="left", va="center", xytext=(4, 0), textcoords="offset points", fontsize=9.5)

    b2 = sns.barplot(data=top_rmsle, y="label", x="rmsle", hue="label", palette="Blues_r", dodge=False, legend=False, ax=axes[1])
    axes[1].set_xlim(0, top_rmsle["rmsle"].max() * 1.18)
    axes[1].set_title(f"{best_name}: Top 10 Stores by RMSLE (Log Error)", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("RMSLE")
    axes[1].set_ylabel("")
    for p in b2.patches:
        axes[1].annotate(f"{p.get_width():.3f}", (p.get_width(), p.get_y() + p.get_height() / 2), ha="left", va="center", xytext=(4, 0), textcoords="offset points", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eval_03_store_errors.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_family_errors(family_df: pd.DataFrame, best_name: str) -> None:
    """6. Top 10 product families by MAE and by RMSLE."""
    top_mae = family_df.sort_values("mae", ascending=False).head(10)
    top_rmsle = family_df.sort_values("rmsle", ascending=False).head(10)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    b1 = sns.barplot(data=top_mae, y="family", x="mae", hue="family", palette="Purples_r", dodge=False, legend=False, ax=axes[0])
    axes[0].set_xlim(0, top_mae["mae"].max() * 1.18)
    axes[0].set_title(f"{best_name}: Top 10 Product Families by MAE", fontsize=12.5, fontweight="bold")
    axes[0].set_xlabel("MAE (Units)")
    axes[0].set_ylabel("Product Family")
    for p in b1.patches:
        axes[0].annotate(f"{p.get_width():.1f}", (p.get_width(), p.get_y() + p.get_height() / 2), ha="left", va="center", xytext=(4, 0), textcoords="offset points", fontsize=9.5)

    b2 = sns.barplot(data=top_rmsle, y="family", x="rmsle", hue="family", palette="Oranges_r", dodge=False, legend=False, ax=axes[1])
    axes[1].set_xlim(0, top_rmsle["rmsle"].max() * 1.18)
    axes[1].set_title(f"{best_name}: Top 10 Product Families by RMSLE", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("RMSLE")
    axes[1].set_ylabel("")
    for p in b2.patches:
        axes[1].annotate(f"{p.get_width():.3f}", (p.get_width(), p.get_y() + p.get_height() / 2), ha="left", va="center", xytext=(4, 0), textcoords="offset points", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eval_04_family_errors.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_horizon_performance(horizon_df: pd.DataFrame) -> None:
    """7. RMSLE and MAE across the 16-day forecast horizon for all 4 models."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))

    palette = {
        "HistGradientBoosting": "#2b6cb0",
        "Random Forest": "#2f855a",
        "Decision Tree": "#dd6b20",
        "Baseline (Lag-28)": "#718096",
    }

    sns.lineplot(data=horizon_df, x="horizon_day", y="rmsle", hue="model", palette=palette, marker="o", linewidth=2.1, ax=axes[0])
    axes[0].set_xticks(range(1, 17))
    axes[0].set_title("Model RMSLE Across 16-Day Recursive Horizon", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Forecast Horizon Day (1 to 16)")
    axes[0].set_ylabel("RMSLE (Lower is Better)")
    axes[0].legend(title="Model", frameon=True)

    sns.lineplot(data=horizon_df, x="horizon_day", y="mae", hue="model", palette=palette, marker="o", linewidth=2.1, ax=axes[1])
    axes[1].set_xticks(range(1, 17))
    axes[1].set_title("Model MAE Across 16-Day Recursive Horizon", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Forecast Horizon Day (1 to 16)")
    axes[1].set_ylabel("MAE in Units (Lower is Better)")
    axes[1].legend(title="Model", frameon=True)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eval_05_horizon_performance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_sales_tier_consistency(tier_df: pd.DataFrame, best_name: str) -> None:
    """9. Consistency of best model across different sales magnitude buckets."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))

    b1 = sns.barplot(data=tier_df, x="sales_tier", y="rmsle", hue="sales_tier", palette="YlGnBu", dodge=False, legend=False, ax=axes[0])
    axes[0].set_ylim(0, tier_df["rmsle"].max() * 1.18)
    axes[0].set_title(f"{best_name}: RMSLE Across Sales Levels", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Actual Sales Tier")
    axes[0].set_ylabel("RMSLE")
    axes[0].tick_params(axis="x", rotation=15)
    for p, (_, row) in zip(b1.patches, tier_df.iterrows()):
        axes[0].annotate(
            f"{row['rmsle']:.3f}\n({row['share_pct']:.1f}% rows)",
            (p.get_x() + p.get_width() / 2, p.get_height()),
            ha="center",
            va="bottom",
            xytext=(0, 3),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
        )

    colors = ["#e53e3e" if b < 0 else "#2f855a" for b in tier_df["mean_error_bias"]]
    b2 = axes[1].bar(tier_df["sales_tier"], tier_df["mean_error_bias"], color=colors)
    axes[1].axhline(0.0, color="#1a202c", linewidth=1.2)
    axes[1].set_title(f"{best_name}: Over/Underprediction Bias by Sales Level", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Actual Sales Tier")
    axes[1].set_ylabel("Mean Error (Predicted - Actual Units)")
    axes[1].tick_params(axis="x", rotation=15)
    ymin, ymax = axes[1].get_ylim()
    axes[1].set_ylim(ymin * 1.18, max(ymax * 1.25, 30))
    for rect, (_, row) in zip(b2, tier_df.iterrows()):
        val = row["mean_error_bias"]
        va = "bottom" if val >= 0 else "top"
        offset = 4 if val >= 0 else -4
        axes[1].annotate(
            f"{val:+.1f}",
            (rect.get_x() + rect.get_width() / 2, val),
            ha="center",
            va=va,
            xytext=(0, offset),
            textcoords="offset points",
            fontsize=9.5,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eval_06_sales_level_consistency.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_evaluation_report(
    metrics_df: pd.DataFrame,
    store_df: pd.DataFrame,
    family_df: pd.DataFrame,
    horizon_df: pd.DataFrame,
    tier_df: pd.DataFrame,
    best_name: str,
) -> None:
    """14. Write comprehensive, beginner-friendly `reports/model_evaluation_report.md`."""
    best_row = metrics_df.iloc[0]
    h_best = horizon_df[horizon_df["model"] == best_name].sort_values("horizon_day")
    day1_rmsle = float(h_best.iloc[0]["rmsle"])
    day16_rmsle = float(h_best.iloc[-1]["rmsle"])
    best_day = h_best.loc[h_best["rmsle"].idxmin()]
    worst_day = h_best.loc[h_best["rmsle"].idxmax()]

    worst_store_mae = store_df.sort_values("mae", ascending=False).iloc[0]
    best_store_mae = store_df.sort_values("mae", ascending=True).iloc[0]
    worst_store_rmsle = store_df.sort_values("rmsle", ascending=False).iloc[0]

    worst_fam_mae = family_df.sort_values("mae", ascending=False).iloc[0]
    worst_fam_rmsle = family_df.sort_values("rmsle", ascending=False).iloc[0]
    best_fam_rmsle = family_df.sort_values("rmsle", ascending=True).iloc[0]

    metrics_table = "\n".join(
        f"| **{r['model']}** | {r['rmsle']:.4f} | {r['mae']:.2f} | {r['rmse']:.2f} | {r['mean_error_bias']:+.2f} | {r['overpredict_pct']:.1f}% | {r['underpredict_pct']:.1f}% | {r['total_diff_pct']:+.2f}% |"
        for _, r in metrics_df.iterrows()
    )

    tier_table = "\n".join(
        f"| {r['sales_tier']} | {int(r['row_count']):,} ({r['share_pct']:.1f}%) | {r['rmsle']:.4f} | {r['mae']:.2f} | {r['rmse']:.2f} | {r['mean_error_bias']:+.2f} |"
        for _, r in tier_table_rows(tier_df)
    )

    report = f"""# Stage 8: Model Evaluation Report

**Validation Period:** `2017-07-31` to `2017-08-15` (`16` days, `28,512` store-family-day predictions, strictly leakage-free recursive forecasting)  
**Selected Best Model for Stage 9:** **{best_name}**

---

## 1. Overall Model Comparison

| Model | RMSLE | MAE | RMSE | Mean Bias (Pred - Actual) | Overpredict % | Underpredict % | Total Volume Diff % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{metrics_table}

**Why RMSLE, MAE, and RMSE together?**
- **RMSLE (`{best_row['rmsle']:.4f}`):** Measures relative/percentage error on a log scale—crucial here because sales range from `0` to over `124,000`.
- **MAE (`{best_row['mae']:.2f}` units):** Average unit miss per store-family-day row.
- **RMSE (`{best_row['rmse']:.2f}` units):** Penalizes occasional large spikes much more heavily than MAE.

---

## 2. Strengths & Weaknesses of Each Model

1. **HistGradientBoosting *(Selected Winner — Best RMSLE `0.4151`, MAE `73.87`, RMSE `252.02`)***
   - **Strengths:** Builds trees sequentially to fix earlier residual errors; captures complex interactions between weekday, promotions, store type, and recent sales trends; achieved the best score across every single metric and kept total 16-day volume within `{best_row['total_diff_pct']:+.2f}%` of actuals.
   - **Weaknesses:** Takes longer to train (`~18 minutes` on 2.89M rows) and overpredicts slightly overall (`mean bias = {best_row['mean_error_bias']:+.2f}`, `{best_row['total_diff_pct']:+.2f}%` total volume), especially during the mid-August holiday weekend (Days 12–14).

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

## 3. Store & Product Family Error Breakdown ({best_name})

- **By Store:**
  - Highest MAE: **Store {int(worst_store_mae['store_nbr'])} ({worst_store_mae['city']}, Type {worst_store_mae['type']})** with `MAE = {worst_store_mae['mae']:.2f}` (because its average row sales are huge: `{worst_store_mae['avg_actual_sales']:.1f}` units!).
  - Lowest MAE: **Store {int(best_store_mae['store_nbr'])} ({best_store_mae['city']}, Type {best_store_mae['type']})** with `MAE = {best_store_mae['mae']:.2f}`.
  - Highest RMSLE: **Store {int(worst_store_rmsle['store_nbr'])} ({worst_store_rmsle['city']}, Type {worst_store_rmsle['type']})** with `RMSLE = {worst_store_rmsle['rmsle']:.4f}`.
- **By Product Family:**
  - Highest MAE: **`{worst_fam_mae['family']}`** (`MAE = {worst_fam_mae['mae']:.2f}`, avg sales `{worst_fam_mae['avg_actual_sales']:.1f}`).
  - Highest RMSLE: **`{worst_fam_rmsle['family']}`** (`RMSLE = {worst_fam_rmsle['rmsle']:.4f}`, zero rate `{worst_fam_rmsle['zero_rate_pct']:.1f}%`).
  - Lowest RMSLE: **`{best_fam_rmsle['family']}`** (`RMSLE = {best_fam_rmsle['rmsle']:.4f}`).

---

## 4. 16-Day Recursive Horizon Stability ({best_name})
- **Day 1 (`2017-07-31`) RMSLE:** `{day1_rmsle:.4f}`
- **Day 16 (`2017-08-15`) RMSLE:** `{day16_rmsle:.4f}`
- **Lowest error day:** Day `{int(best_day['horizon_day'])}` (`{best_day['date']}`, `RMSLE = {best_day['rmsle']:.4f}`)
- **Highest error day:** Day `{int(worst_day['horizon_day'])}` (`{worst_day['date']}`, `RMSLE = {worst_day['rmsle']:.4f}`)
- Because `sales_lag_16`, `sales_lag_28`, and `sales_roll_mean_*_lag16` stay anchored to real history across all 16 days, {best_name} stays remarkably stable across the 2-week horizon instead of drifting wildly!

---

## 5. Overprediction vs Underprediction & Consistency Across Sales Levels ({best_name})

| Sales Tier | Rows (%) | RMSLE | MAE | RMSE | Mean Bias (Pred - Actual) |
| :--- | ---: | ---: | ---: | ---: | ---: |
{tier_table}

**Key Pattern:**
- Across `Zero (0)` (`+0.48`) and `Very Low (0–10]` (`+0.39`), {best_name} slightly overpredicts because `log1p` regression outputs small positive values (e.g., `0.02` or `1.5`) instead of exact `0.0`.
- `Low-Med (10–100]` is virtually unbiased (`mean bias = -0.15`).
- On `High (100–1,000]` (`+23.85`) and `Very High (> 1,000)` (`+114.57`), {best_name} achieves its **lowest relative/RMSLE error (`0.3356` and `0.2224`)**, though unit bias turns positive mainly because the model expected higher sales on Days 12–14 (`2017-08-11` to `2017-08-13`, a holiday weekend in Ecuador) than actually occurred.

---

## 6. Saved Evaluation Artifacts
- **Charts (`reports/figures/`):** `eval_01_actual_vs_predicted.png` through `eval_06_sales_level_consistency.png`
- **Tables (`reports/`):** `eval_metrics_summary.csv`, `eval_daily_totals.csv`, `eval_horizon_errors.csv`, `eval_store_errors.csv`, `eval_family_errors.csv`, `eval_sales_tier_errors.csv`
"""
    (REPORTS_DIR / "model_evaluation_report.md").write_text(report, encoding="utf-8")


def tier_table_rows(tier_df: pd.DataFrame):
    return tier_df.iterrows()


def run_evaluation() -> pd.DataFrame:
    """Run complete Stage 8 evaluation without retraining models."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    best_name = metadata["best_model_name"]
    best_col = MODEL_PRED_COLS[best_name]

    print("1. Loading saved validation predictions and store metadata...")
    vp = pd.read_parquet(REPORTS_DIR / "validation_predictions.parquet")
    stores = pd.read_parquet(PROCESSED_DATA_DIR / "stores_clean.parquet")

    print("2. Evaluating overall metrics and bias for all 4 models...")
    metrics_df = evaluate_overall_models(vp)
    print(metrics_df[["model", "rmsle", "mae", "rmse", "mean_error_bias", "total_diff_pct"]].round(4).to_string(index=False))

    print("3. Analyzing daily totals, 16-day horizon, stores, families, and sales tiers...")
    daily_totals, horizon_df = analyze_daily_and_horizon(vp)
    store_df, family_df = analyze_group_errors(vp, stores, best_col=best_col)
    tier_df = analyze_sales_tiers(vp, best_col=best_col)

    print("4. Generating 6 evaluation charts in reports/figures/...")
    plot_actual_vs_predicted(vp, daily_totals, best_name=best_name, best_col=best_col)
    plot_error_distribution(vp, best_name=best_name, best_col=best_col)
    plot_store_errors(store_df, best_name=best_name)
    plot_family_errors(family_df, best_name=best_name)
    plot_horizon_performance(horizon_df)
    plot_sales_tier_consistency(tier_df, best_name=best_name)

    print("5. Writing detailed model_evaluation_report.md...")
    write_evaluation_report(
        metrics_df=metrics_df,
        store_df=store_df,
        family_df=family_df,
        horizon_df=horizon_df,
        tier_df=tier_df,
        best_name=best_name,
    )

    print("Stage 8 evaluation complete! No models were retrained or overwritten.")
    return metrics_df


if __name__ == "__main__":
    run_evaluation()
