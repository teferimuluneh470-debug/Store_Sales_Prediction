"""
Stage 4: Exploratory Data Analysis (EDA).

Loads the cleaned datasets from `data/processed/`, performs step-by-step
statistical exploration, saves summary tables to `reports/`, and saves
Matplotlib/Seaborn visualizations to `reports/figures/`.
"""

import matplotlib

# Use a non-interactive backend so charts save cleanly to files
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, PROCESSED_DATA_DIR, REPORTS_DIR

# Set a clean visual style for all charts
sns.set_theme(style="whitegrid", palette="deep")


def load_prepared_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load cleaned train_prepared and transactions_clean datasets."""
    train = pd.read_parquet(PROCESSED_DATA_DIR / "train_prepared.parquet")
    transactions = pd.read_parquet(PROCESSED_DATA_DIR / "transactions_clean.parquet")
    return train, transactions


def analyze_structure_and_missing(train: pd.DataFrame, transactions: pd.DataFrame) -> str:
    """Step 1 & 2: Summarize dataset size, types, date range, and missing values."""
    lines = [
        "=" * 70,
        "1. DATASET OVERVIEW & MISSING VALUES",
        "=" * 70,
        f"train_prepared shape: {train.shape[0]:,} rows x {train.shape[1]} columns",
        f"Date range: {train['date'].min().date()} to {train['date'].max().date()}",
        f"Unique stores: {train['store_nbr'].nunique()}",
        f"Unique product families: {train['family'].nunique()}",
        f"Total missing values in train_prepared: {int(train.isna().sum().sum())}",
        f"Total missing values in transactions_clean: {int(transactions.isna().sum().sum())}",
        "",
        "Column Data Types:",
        train.dtypes.astype(str).to_string(),
        "",
    ]
    return "\n".join(lines)


def analyze_sales_distribution(train: pd.DataFrame) -> str:
    """Step 3: Analyze numeric sales distribution and zero-sales frequency."""
    sales = train["sales"]
    zero_count = int((sales == 0).sum())
    zero_pct = (sales == 0).mean() * 100
    stats = sales.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.99])

    # Plot raw sales (trimmed at 99th percentile for readability) vs log1p(sales)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    p99 = float(sales.quantile(0.99))
    sns.histplot(sales[sales <= p99], bins=50, ax=axes[0], color="#2b6cb0")
    axes[0].set_title("Daily Sales Distribution (Up to 99th Percentile)")
    axes[0].set_xlabel("Sales")
    axes[0].set_ylabel("Row Count")

    sns.histplot(np.log1p(sales), bins=50, ax=axes[1], color="#2f855a")
    axes[1].set_title("Log-Transformed Sales Distribution: log(1 + sales)")
    axes[1].set_xlabel("log1p(Sales)")
    axes[1].set_ylabel("Row Count")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_sales_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    lines = [
        "=" * 70,
        "2. SALES DISTRIBUTION SUMMARY",
        "=" * 70,
        f"Zero-sales rows: {zero_count:,} ({zero_pct:.2f}% of all rows)",
        f"Skewness of sales: {float(sales.skew()):.2f}",
        "",
        "Sales Summary Statistics:",
        stats.round(2).to_string(),
        "",
    ]
    return "\n".join(lines)


def analyze_time_trends(train: pd.DataFrame) -> str:
    """Step 4: Identify monthly trends and day-of-week sales patterns."""
    # Group by year-month for long-term trend (exclude incomplete Aug 2017 for clean monthly comparison, or mark it)
    monthly = (
        train.assign(year_month=train["date"].dt.to_period("M"))
        .groupby("year_month", as_index=False)
        .agg(total_sales=("sales", "sum"), avg_sales=("sales", "mean"), days=("date", "nunique"))
    )
    monthly["year_month_dt"] = monthly["year_month"].dt.to_timestamp()
    monthly_complete = monthly[monthly["days"] >= 28].copy()

    # Day of week average sales
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow = (
        train.assign(day_name=train["date"].dt.day_name())
        .groupby("day_name", as_index=False)["sales"]
        .mean()
    )
    dow["day_name"] = pd.Categorical(dow["day_name"], categories=day_order, ordered=True)
    dow = dow.sort_values("day_name")

    # Yearly total & average sales
    yearly = (
        train.assign(year=train["date"].dt.year)
        .groupby("year", as_index=False)
        .agg(total_sales=("sales", "sum"), avg_daily_row_sales=("sales", "mean"), days=("date", "nunique"))
    )

    # Save figure
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    sns.lineplot(
        data=monthly_complete,
        x="year_month_dt",
        y="total_sales",
        marker="o",
        ax=axes[0],
        color="#2b6cb0",
    )
    axes[0].set_title("Monthly Total Sales Trend (Complete Months, 2013-2017)")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Total Sales")

    sns.barplot(data=dow, x="day_name", y="sales", ax=axes[1], color="#dd6b20")
    axes[1].set_title("Average Sales by Day of Week")
    axes[1].set_xlabel("Day of Week")
    axes[1].set_ylabel("Average Sales per Store-Family")
    axes[1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_sales_over_time.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    monthly.drop(columns=["year_month_dt"]).to_csv(REPORTS_DIR / "eda_monthly_sales.csv", index=False)

    peak_month = monthly_complete.loc[monthly_complete["total_sales"].idxmax()]
    best_dow = dow.loc[dow["sales"].idxmax()]
    worst_dow = dow.loc[dow["sales"].idxmin()]

    lines = [
        "=" * 70,
        "3. TIME TRENDS (YEARLY, MONTHLY, DAY OF WEEK)",
        "=" * 70,
        "Yearly Sales Summary:",
        yearly.round(2).to_string(index=False),
        "",
        f"Highest complete month: {peak_month['year_month']} (total sales = {peak_month['total_sales']:,.2f})",
        f"Highest average day of week: {best_dow['day_name']} (avg = {best_dow['sales']:.2f})",
        f"Lowest average day of week: {worst_dow['day_name']} (avg = {worst_dow['sales']:.2f})",
        "",
    ]
    return "\n".join(lines)


def analyze_stores_and_families(train: pd.DataFrame) -> str:
    """Step 5: Compare sales across stores, store types, and product families."""
    store_summary = (
        train.groupby(["store_nbr", "city", "state", "type", "cluster"], as_index=False)
        .agg(total_sales=("sales", "sum"), avg_sales=("sales", "mean"))
        .sort_values("total_sales", ascending=False)
    )
    store_summary.to_csv(REPORTS_DIR / "eda_store_summary.csv", index=False)

    type_summary = (
        train.groupby("type", as_index=False)
        .agg(store_count=("store_nbr", "nunique"), total_sales=("sales", "sum"), avg_sales=("sales", "mean"))
        .sort_values("avg_sales", ascending=False)
    )

    family_summary = (
        train.groupby("family", as_index=False)
        .agg(total_sales=("sales", "sum"), avg_sales=("sales", "mean"), zero_pct=("sales", lambda s: (s == 0).mean() * 100))
        .sort_values("total_sales", ascending=False)
    )
    family_summary.to_csv(REPORTS_DIR / "eda_family_summary.csv", index=False)

    # Plot Store comparison (Top 15 stores + Store Type average)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    top15_stores = store_summary.head(15).copy()
    top15_stores["store_label"] = "Store " + top15_stores["store_nbr"].astype(str) + " (" + top15_stores["city"] + ")"
    sns.barplot(data=top15_stores, y="store_label", x="total_sales", ax=axes[0], color="#3182ce")
    axes[0].set_title("Top 15 Stores by Total Sales")
    axes[0].set_xlabel("Total Sales")
    axes[0].set_ylabel("Store")

    sns.barplot(data=type_summary, x="type", y="avg_sales", ax=axes[1], color="#38a169")
    axes[1].set_title("Average Sales by Store Type")
    axes[1].set_xlabel("Store Type")
    axes[1].set_ylabel("Average Sales per Row")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_store_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot Top 15 Product Families
    fig, ax = plt.subplots(figsize=(12, 6))
    top15_families = family_summary.head(15)
    sns.barplot(data=top15_families, y="family", x="total_sales", ax=ax, color="#805ad5")
    ax.set_title("Top 15 Product Families by Total Sales")
    ax.set_xlabel("Total Sales")
    ax.set_ylabel("Product Family")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_family_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    top5_share = (family_summary.head(5)["total_sales"].sum() / family_summary["total_sales"].sum()) * 100

    lines = [
        "=" * 70,
        "4. STORE & PRODUCT FAMILY COMPARISON",
        "=" * 70,
        "Top 10 Stores by Total Sales:",
        store_summary.head(10).round(2).to_string(index=False),
        "",
        "Store Type Performance:",
        type_summary.round(2).to_string(index=False),
        "",
        f"Top 5 Product Families share of total sales: {top5_share:.2f}%",
        "Top 10 Product Families by Total Sales:",
        family_summary.head(10).round(2).to_string(index=False),
        "",
        "Bottom 5 Product Families by Total Sales:",
        family_summary.tail(5).round(2).to_string(index=False),
        "",
    ]
    return "\n".join(lines)


def analyze_external_factors(train: pd.DataFrame, transactions: pd.DataFrame) -> str:
    """Step 6 & 7: Explore impact of promotions, holidays, oil prices, and transactions."""
    promo_summary = (
        train.assign(has_promo=train["onpromotion"] > 0)
        .groupby("has_promo", as_index=False)
        .agg(row_count=("sales", "count"), avg_sales=("sales", "mean"), median_sales=("sales", "median"))
    )

    holiday_summary = (
        train.groupby("is_holiday", as_index=False)
        .agg(row_count=("sales", "count"), avg_sales=("sales", "mean"), median_sales=("sales", "median"))
    )

    # Daily store totals to check correlation with oil price & transactions
    daily_total = train.groupby("date", as_index=False).agg(
        total_sales=("sales", "sum"),
        total_promo=("onpromotion", "sum"),
        oil_price=("dcoilwtico", "first"),
    )
    daily_tx = transactions.groupby("date", as_index=False)["transactions"].sum()
    daily_merged = daily_total.merge(daily_tx, on="date", how="inner")

    corr_oil = float(daily_merged["total_sales"].corr(daily_merged["oil_price"]))
    corr_tx = float(daily_merged["total_sales"].corr(daily_merged["transactions"]))
    corr_promo = float(daily_merged["total_sales"].corr(daily_merged["total_promo"]))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    promo_plot = promo_summary.assign(label=promo_summary["has_promo"].map({False: "No Promotion", True: "On Promotion"}))
    sns.barplot(data=promo_plot, x="label", y="avg_sales", ax=axes[0], color="#319795")
    axes[0].set_title("Average Sales: Promotion vs No Promotion")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Average Sales")

    hol_plot = holiday_summary.assign(label=holiday_summary["is_holiday"].map({0: "Regular Day", 1: "Holiday"}))
    sns.barplot(data=hol_plot, x="label", y="avg_sales", ax=axes[1], color="#d69e2e")
    axes[1].set_title("Average Sales: Holiday vs Regular Day")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Average Sales")

    sns.scatterplot(data=daily_merged, x="oil_price", y="total_sales", alpha=0.45, ax=axes[2], color="#e53e3e")
    axes[2].set_title(f"Daily Total Sales vs Oil Price (r = {corr_oil:.2f})")
    axes[2].set_xlabel("Oil Price (dcoilwtico)")
    axes[2].set_ylabel("Daily Total Sales")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_promotions_holidays_oil.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    lines = [
        "=" * 70,
        "5. EXTERNAL FACTORS (PROMOTIONS, HOLIDAYS, OIL, TRANSACTIONS)",
        "=" * 70,
        "Promotion Impact:",
        promo_summary.round(2).to_string(index=False),
        "",
        "Holiday Impact:",
        holiday_summary.round(2).to_string(index=False),
        "",
        "Daily Correlations with Total Sales:",
        f"- Transactions vs Total Sales: r = {corr_tx:.3f}",
        f"- Total Items on Promotion vs Total Sales: r = {corr_promo:.3f}",
        f"- Oil Price vs Total Sales: r = {corr_oil:.3f}",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """Run all Stage 4 EDA steps and save outputs to reports/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading cleaned datasets from data/processed/...")
    train, transactions = load_prepared_data()

    sections = [
        analyze_structure_and_missing(train, transactions),
        analyze_sales_distribution(train),
        analyze_time_trends(train),
        analyze_stores_and_families(train),
        analyze_external_factors(train, transactions),
    ]

    report_text = "\n".join(sections)
    report_path = REPORTS_DIR / "eda_summary.txt"
    report_path.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"Saved EDA summary report to: {report_path}")
    print(f"Saved charts to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
