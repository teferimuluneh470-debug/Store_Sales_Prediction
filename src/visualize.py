"""
Stage 5: Data Visualization & Business Insights Report.

Builds on Stage 4 EDA by creating publication-quality, presentation-ready
charts with clean currency/unit formatting, legends, bar value labels, and
clear titles. Saves all new charts to `reports/figures/` without modifying
Stage 4 EDA outputs, and generates `reports/business_insights_report.md`.
"""

import matplotlib

# Render plots to files without needing a display window
matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, PROCESSED_DATA_DIR, REPORTS_DIR

# Consistent, clean visual styling across all Stage 5 charts
sns.set_theme(style="whitegrid", context="notebook")


def _millions_fmt(x: float, _pos: int) -> str:
    """Format large numbers in millions (e.g., 25,000,000 -> 25M)."""
    if abs(x) >= 1_000_000:
        return f"{x / 1_000_000:.1f}M" if (x % 1_000_000) != 0 else f"{x / 1_000_000:.0f}M"
    if abs(x) >= 1_000:
        return f"{x / 1_000:.0f}K"
    return f"{x:.0f}"


def _thousands_fmt(x: float, _pos: int) -> str:
    """Format axis ticks with commas (e.g., 1000 -> 1,000)."""
    return f"{x:,.0f}"


def plot_overall_trends(train: pd.DataFrame) -> dict:
    """1. Daily sales trend with 30-day rolling average + weekly total sales trend."""
    daily = (
        train.groupby("date", as_index=False)["sales"]
        .sum()
        .sort_values("date")
    )
    daily["rolling_30d"] = daily["sales"].rolling(window=30, min_periods=7).mean()

    weekly = (
        daily.set_index("date")["sales"]
        .resample("W-SUN")
        .sum()
        .reset_index()
    )
    # Drop partial first/last weeks with fewer than 7 days if needed for fair visual
    week_counts = train.groupby(train["date"].dt.to_period("W-SUN"))["date"].nunique()
    complete_weeks = week_counts[week_counts >= 6].index.to_timestamp(how="end").normalize()
    weekly_clean = weekly[weekly["date"].dt.normalize().isin(complete_weeks)].copy()

    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=False)

    # Top panel: Daily sales + 30-day moving average
    axes[0].plot(daily["date"], daily["sales"], color="#90cdf4", alpha=0.65, linewidth=0.9, label="Daily Total Sales")
    axes[0].plot(daily["date"], daily["rolling_30d"], color="#1a365d", linewidth=2.2, label="30-Day Moving Average")
    axes[0].set_title("Overall Daily Store Sales & 30-Day Moving Average (2013–2017)", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Total Daily Sales (Units)")
    axes[0].yaxis.set_major_formatter(FuncFormatter(_millions_fmt))
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[0].legend(loc="upper left", frameon=True)

    # Bottom panel: Weekly total sales
    axes[1].plot(weekly_clean["date"], weekly_clean["sales"], color="#2b6cb0", linewidth=1.6, label="Weekly Total Sales")
    axes[1].fill_between(weekly_clean["date"], weekly_clean["sales"], color="#bee3f8", alpha=0.45)
    axes[1].set_title("Weekly Total Sales Trend (Complete Weeks, 2013–2017)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Total Weekly Sales (Units)")
    axes[1].yaxis.set_major_formatter(FuncFormatter(_millions_fmt))
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[1].legend(loc="upper left", frameon=True)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "viz_01_overall_sales_trends.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    peak_day = daily.loc[daily["sales"].idxmax()]
    return {
        "peak_day_date": str(peak_day["date"].date()),
        "peak_day_sales": float(peak_day["sales"]),
        "avg_daily_total_sales": float(daily["sales"].mean()),
    }


def plot_monthly_and_yearly(train: pd.DataFrame) -> dict:
    """2. Year-over-year monthly seasonality lines + yearly total/daily comparison."""
    df_time = train.assign(
        year=train["date"].dt.year,
        month=train["date"].dt.month,
    )

    monthly_ym = (
        df_time.groupby(["year", "month"], as_index=False)
        .agg(total_sales=("sales", "sum"), days=("date", "nunique"))
    )
    monthly_complete = monthly_ym[monthly_ym["days"] >= 28].copy()

    yearly = (
        df_time.groupby("year", as_index=False)
        .agg(total_sales=("sales", "sum"), days=("date", "nunique"))
    )
    yearly["avg_daily_system_sales"] = yearly["total_sales"] / yearly["days"]
    yearly["year_label"] = yearly["year"].astype(str)
    yearly.loc[yearly["year"] == 2017, "year_label"] = "2017\n(Jan-Aug)"

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: Monthly Seasonality by Year
    palette = sns.color_palette("viridis", n_colors=monthly_complete["year"].nunique())
    sns.lineplot(
        data=monthly_complete,
        x="month",
        y="total_sales",
        hue="year",
        palette=palette,
        marker="o",
        linewidth=2.2,
        ax=axes[0],
    )
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    axes[0].set_xticks(range(1, 13))
    axes[0].set_xticklabels(month_names)
    axes[0].yaxis.set_major_formatter(FuncFormatter(_millions_fmt))
    axes[0].set_ylim(8_000_000, monthly_complete["total_sales"].max() * 1.13)
    axes[0].set_title("Monthly Sales Seasonality Across Years (Complete Months)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Monthly Total Sales (Units)")
    axes[0].legend(title="Year", loc="upper right", ncol=3, frameon=True)

    # Right: Yearly Total Sales with value labels + daily avg subtitle
    bars = sns.barplot(data=yearly, x="year_label", y="total_sales", hue="year_label", palette="Blues_d", legend=False, ax=axes[1])
    axes[1].yaxis.set_major_formatter(FuncFormatter(_millions_fmt))
    axes[1].set_title("Yearly Total Sales Comparison (2013–2017)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Total Sales (Units)")
    axes[1].set_ylim(0, yearly["total_sales"].max() * 1.15)

    for patch, (_, row) in zip(bars.patches, yearly.iterrows()):
        axes[1].annotate(
            f"{row['total_sales'] / 1_000_000:.1f}M\n({row['avg_daily_system_sales'] / 1_000:.0f}K/day)",
            (patch.get_x() + patch.get_width() / 2, patch.get_height()),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            xytext=(0, 4),
            textcoords="offset points",
        )

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "viz_02_monthly_yearly_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    return {"yearly": yearly.to_dict(orient="records")}


def plot_store_performance(train: pd.DataFrame) -> dict:
    """3. Top 15 stores (colored by store type) + average daily sales by store type."""
    store_perf = (
        train.groupby(["store_nbr", "city", "type"], as_index=False)
        .agg(total_sales=("sales", "sum"), avg_row_sales=("sales", "mean"))
        .sort_values("total_sales", ascending=False)
    )
    top15 = store_perf.head(15).copy()
    top15["label"] = "Store " + top15["store_nbr"].astype(str) + " (" + top15["city"] + ")"

    type_perf = (
        train.groupby("type", as_index=False)
        .agg(stores=("store_nbr", "nunique"), total_sales=("sales", "sum"), avg_row_sales=("sales", "mean"))
        .sort_values("avg_row_sales", ascending=False)
    )

    type_colors = {"A": "#1f77b4", "B": "#2ca02c", "C": "#ff7f0e", "D": "#9467bd", "E": "#8c564b"}

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    sns.barplot(
        data=top15,
        y="label",
        x="total_sales",
        hue="type",
        palette=type_colors,
        dodge=False,
        ax=axes[0],
    )
    axes[0].xaxis.set_major_formatter(FuncFormatter(_millions_fmt))
    axes[0].set_xlim(0, top15["total_sales"].max() * 1.18)
    axes[0].set_title("Top 15 Stores by Total Sales (Colored by Store Type)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Total Sales (Units)")
    axes[0].set_ylabel("Store")
    axes[0].legend(title="Store Type", loc="lower right", frameon=True)

    for patch in axes[0].patches:
        width = patch.get_width()
        if width > 0:
            axes[0].annotate(
                f"{width / 1_000_000:.1f}M",
                (width, patch.get_y() + patch.get_height() / 2),
                ha="left",
                va="center",
                fontsize=9,
                xytext=(4, 0),
                textcoords="offset points",
            )

    bars2 = sns.barplot(
        data=type_perf,
        x="type",
        y="avg_row_sales",
        hue="type",
        palette=type_colors,
        legend=False,
        ax=axes[1],
    )
    axes[1].set_ylim(0, type_perf["avg_row_sales"].max() * 1.18)
    axes[1].set_title("Average Sales per Store-Family-Day by Store Type", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Store Type")
    axes[1].set_ylabel("Average Sales (Units)")

    for patch, (_, row) in zip(bars2.patches, type_perf.iterrows()):
        axes[1].annotate(
            f"{row['avg_row_sales']:.1f}\n({int(row['stores'])} stores)",
            (patch.get_x() + patch.get_width() / 2, patch.get_height()),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            xytext=(0, 4),
            textcoords="offset points",
        )

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "viz_03_store_performance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    return {
        "top_store": store_perf.iloc[0].to_dict(),
        "bottom_store": store_perf.iloc[-1].to_dict(),
    }


def plot_family_performance(train: pd.DataFrame) -> dict:
    """4. Top 15 product families with % share + Top 5 vs Rest revenue split."""
    fam = (
        train.groupby("family", as_index=False)["sales"]
        .sum()
        .sort_values("sales", ascending=False)
    )
    total_all = float(fam["sales"].sum())
    fam["share_pct"] = (fam["sales"] / total_all) * 100
    top15 = fam.head(15).copy()

    top5_sum = float(fam.head(5)["sales"].sum())
    rest_sum = total_all - top5_sum
    split_df = pd.DataFrame(
        {
            "group": ["Top 5 Families\n(Grocery I, Beverages,\nProduce, Cleaning, Dairy)", "Remaining 28\nProduct Families"],
            "sales": [top5_sum, rest_sum],
            "share_pct": [(top5_sum / total_all) * 100, (rest_sum / total_all) * 100],
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [2.2, 1]})

    bars = sns.barplot(data=top15, y="family", x="sales", hue="family", palette="Purples_r", legend=False, ax=axes[0])
    axes[0].xaxis.set_major_formatter(FuncFormatter(_millions_fmt))
    axes[0].set_xlim(0, top15["sales"].max() * 1.22)
    axes[0].set_title("Top 15 Product Families by Total Sales", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Total Sales (Units)")
    axes[0].set_ylabel("Product Family")

    for patch, (_, row) in zip(bars.patches, top15.iterrows()):
        axes[0].annotate(
            f"{row['sales'] / 1_000_000:.1f}M ({row['share_pct']:.1f}%)",
            (patch.get_width(), patch.get_y() + patch.get_height() / 2),
            ha="left",
            va="center",
            fontsize=9,
            xytext=(4, 0),
            textcoords="offset points",
        )

    bars2 = sns.barplot(data=split_df, x="group", y="sales", hue="group", palette=["#553c9a", "#cbd5e0"], legend=False, ax=axes[1])
    axes[1].yaxis.set_major_formatter(FuncFormatter(_millions_fmt))
    axes[1].set_ylim(0, top5_sum * 1.18)
    axes[1].set_title("Revenue Concentration:\nTop 5 vs Other 28 Families", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Total Sales (Units)")

    for patch, (_, row) in zip(bars2.patches, split_df.iterrows()):
        axes[1].annotate(
            f"{row['share_pct']:.1f}%\n({row['sales'] / 1_000_000:.1f}M)",
            (patch.get_x() + patch.get_width() / 2, patch.get_height()),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            xytext=(0, 4),
            textcoords="offset points",
        )

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "viz_04_product_family_performance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    return {"top5_share_pct": (top5_sum / total_all) * 100}


def plot_promotion_effects(train: pd.DataFrame) -> dict:
    """5. Promotion effect: binary comparison + promotion intensity buckets."""
    promo_binary = (
        train.assign(promo_status=np.where(train["onpromotion"] > 0, "On Promotion", "No Promotion"))
        .groupby("promo_status", as_index=False)
        .agg(avg_sales=("sales", "mean"), median_sales=("sales", "median"))
    )

    bins = [-1, 0, 5, 20, 50, 10_000]
    labels = ["0 items", "1-5 items", "6-20 items", "21-50 items", "51+ items"]
    promo_buckets = (
        train.assign(promo_bucket=pd.cut(train["onpromotion"], bins=bins, labels=labels))
        .groupby("promo_bucket", observed=False, as_index=False)
        .agg(avg_sales=("sales", "mean"), row_count=("sales", "count"))
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    melted = promo_binary.melt(id_vars="promo_status", value_vars=["avg_sales", "median_sales"], var_name="Metric", value_name="Sales")
    melted["Metric"] = melted["Metric"].map({"avg_sales": "Mean Sales", "median_sales": "Median Sales"})
    bars1 = sns.barplot(data=melted, x="promo_status", y="Sales", hue="Metric", palette=["#2c7a7b", "#81e6d9"], ax=axes[0])
    axes[0].set_ylim(0, melted["Sales"].max() * 1.18)
    axes[0].set_title("Sales With vs Without Promotions", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Sales (Units)")
    axes[0].legend(title="Statistic", frameon=True)

    for patch in bars1.patches:
        h = patch.get_height()
        if h > 0:
            axes[0].annotate(
                f"{h:,.1f}",
                (patch.get_x() + patch.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                xytext=(0, 3),
                textcoords="offset points",
            )

    bars2 = sns.barplot(data=promo_buckets, x="promo_bucket", y="avg_sales", hue="promo_bucket", palette="YlGnBu", dodge=False, legend=False, ax=axes[1])
    axes[1].set_ylim(0, promo_buckets["avg_sales"].max() * 1.16)
    axes[1].set_title("Average Sales by Number of Promoted Items", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Promoted Items in Store-Family (`onpromotion`)")
    axes[1].set_ylabel("Average Sales (Units)")

    for patch, (_, row) in zip(bars2.patches, promo_buckets.iterrows()):
        axes[1].annotate(
            f"{row['avg_sales']:,.0f}",
            (patch.get_x() + patch.get_width() / 2, patch.get_height()),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            xytext=(0, 3),
            textcoords="offset points",
        )

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "viz_05_promotion_effects.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    return {"promo_buckets": promo_buckets.to_dict(orient="records")}


def plot_holiday_effects(train: pd.DataFrame) -> dict:
    """6. Holiday effects: Regular Day vs Active Holiday vs Event vs Work Day, and by locale."""
    day_category = np.where(
        train["is_holiday"] == 1,
        "Active Holiday",
        np.where(
            train["is_event"] == 1,
            "Special Event",
            np.where(train["is_work_day"] == 1, "Makeup Work Day", "Regular Day"),
        ),
    )
    cat_df = (
        train.assign(day_category=day_category)
        .groupby("day_category", as_index=False)
        .agg(avg_sales=("sales", "mean"), row_count=("sales", "count"))
        .sort_values("avg_sales", ascending=False)
    )

    locale_type = np.where(
        train["is_national_holiday"] == 1,
        "National Holiday",
        np.where(
            train["is_regional_holiday"] == 1,
            "Regional Holiday",
            np.where(train["is_local_holiday"] == 1, "Local Holiday", "Non-Holiday"),
        ),
    )
    loc_df = (
        train.assign(holiday_scope=locale_type)
        .groupby("holiday_scope", as_index=False)
        .agg(avg_sales=("sales", "mean"), row_count=("sales", "count"))
        .sort_values("avg_sales", ascending=False)
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    bars1 = sns.barplot(data=cat_df, x="day_category", y="avg_sales", hue="day_category", palette="Oranges_r", legend=False, ax=axes[0])
    axes[0].set_ylim(0, cat_df["avg_sales"].max() * 1.18)
    axes[0].set_title("Average Sales by Day Type", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Average Sales (Units)")
    axes[0].tick_params(axis="x", rotation=12)

    for patch, (_, row) in zip(bars1.patches, cat_df.iterrows()):
        axes[0].annotate(
            f"{row['avg_sales']:.1f}",
            (patch.get_x() + patch.get_width() / 2, patch.get_height()),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            xytext=(0, 3),
            textcoords="offset points",
        )

    bars2 = sns.barplot(data=loc_df, x="holiday_scope", y="avg_sales", hue="holiday_scope", palette="YlOrBr_r", legend=False, ax=axes[1])
    axes[1].set_ylim(0, loc_df["avg_sales"].max() * 1.18)
    axes[1].set_title("Average Sales by Holiday Scope (National vs Regional vs Local)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Average Sales (Units)")
    axes[1].tick_params(axis="x", rotation=12)

    for patch, (_, row) in zip(bars2.patches, loc_df.iterrows()):
        axes[1].annotate(
            f"{row['avg_sales']:.1f}",
            (patch.get_x() + patch.get_width() / 2, patch.get_height()),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            xytext=(0, 3),
            textcoords="offset points",
        )

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "viz_06_holiday_effects.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    return {
        "day_categories": cat_df.to_dict(orient="records"),
        "holiday_scopes": loc_df.to_dict(orient="records"),
    }


def plot_sales_distribution(train: pd.DataFrame) -> dict:
    """7. Sales distribution: positive-sales histogram with Mean/Median lines + log1p view."""
    sales = train["sales"]
    positive_sales = sales[sales > 0]
    p99 = float(sales.quantile(0.99))
    mean_all = float(sales.mean())
    median_all = float(sales.median())
    zero_pct = float((sales == 0).mean() * 100)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Left: Positive sales up to 99th percentile with Mean & Median reference lines
    sns.histplot(positive_sales[positive_sales <= p99], bins=50, color="#3182ce", ax=axes[0])
    axes[0].axvline(median_all, color="#2f855a", linestyle="--", linewidth=2, label=f"Overall Median = {median_all:.1f}")
    axes[0].axvline(mean_all, color="#e53e3e", linestyle="-", linewidth=2, label=f"Overall Mean = {mean_all:.1f}")
    axes[0].yaxis.set_major_formatter(FuncFormatter(_thousands_fmt))
    axes[0].set_title("Positive Sales Distribution (Up to 99th Percentile)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Sales (Units)")
    axes[0].set_ylabel("Number of Records")
    axes[0].legend(frameon=True)

    # Right: log1p(sales) across all rows, highlighting zero-sales spike
    sns.histplot(np.log1p(sales), bins=50, color="#38a169", ax=axes[1])
    axes[1].yaxis.set_major_formatter(FuncFormatter(_thousands_fmt))
    axes[1].set_title("Log-Transformed Sales Distribution: log(1 + sales)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("log1p(Sales)")
    axes[1].set_ylabel("Number of Records")
    axes[1].text(
        0.97,
        0.92,
        f"Zero-sales rows: {zero_pct:.2f}%\nPositive-sales rows: {100 - zero_pct:.2f}%",
        transform=axes[1].transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f7fafc", "edgecolor": "#cbd5e0"},
    )

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "viz_07_sales_distribution.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    return {"mean": mean_all, "median": median_all, "zero_pct": zero_pct, "p99": p99}


def write_business_report(metrics: dict) -> None:
    """Write a concise, non-technical business insights report in `reports/`."""
    top_store = metrics["stores"]["top_store"]
    promo = metrics["promo"]["promo_buckets"]
    yearly = metrics["yearly"]["yearly"]
    day_cats = {row["day_category"]: row["avg_sales"] for row in metrics["holidays"]["day_categories"]}
    loc_cats = {row["holiday_scope"]: row["avg_sales"] for row in metrics["holidays"]["holiday_scopes"]}

    yearly_lines = "\n".join(
        f"- **{row['year']}**: {row['total_sales']:,.0f} total units "
        f"({row['avg_daily_system_sales']:,.0f} units/day across {int(row['days'])} days)"
        for row in yearly
    )

    promo_lines = "\n".join(
        f"- **{row['promo_bucket']}**: {row['avg_sales']:,.1f} average sales/row"
        for row in promo
    )

    report = f"""# Store Sales Business Insights Report (Stage 5)

This report summarizes the key patterns discovered across **3,000,888 historical sales records** (54 stores, 33 product families, from January 2013 to August 2017) using the polished visualizations saved in `reports/figures/`.

## 1. Overall Growth & Time Trends
- **Consistent Multi-Year Growth:** Daily system-wide sales climbed steadily from 2013 through 2017:
{yearly_lines}
- **Single Highest Sales Day:** `{metrics['trends']['peak_day_date']}` reached **{metrics['trends']['peak_day_sales']:,.0f} units** (average daily system sales across the whole period: **{metrics['trends']['avg_daily_total_sales']:,.0f} units**).
- **Strong December Holiday Seasonality:** Every year peaks sharply in December (especially `2016-12`), making year-end inventory and staffing planning critical.

## 2. Store & Product Category Performance
- **Top Performing Store:** Store **{int(top_store['store_nbr'])} ({top_store['city']}, Type {top_store['type']})** leads all 54 stores with **{top_store['total_sales']:,.0f} total sales**.
- **Store Type Matters:** Type `A` stores are the highest-volume locations, averaging more than twice the sales per record of Type `D` and over three times Type `C`.
- **High Revenue Concentration:** Just **5 product families** (`GROCERY I`, `BEVERAGES`, `PRODUCE`, `CLEANING`, `DAIRY`) generate **{metrics['families']['top5_share_pct']:.2f}%** of all unit sales across the 33 categories.

## 3. Impact of Promotions
Promotions are one of the strongest levers store managers control:
{promo_lines}

## 4. Impact of Holidays & Events
- **Active Holidays vs Regular Days:** Average sales on active holidays reach **{day_cats['Active Holiday']:.1f}** vs **{day_cats['Regular Day']:.1f}** on regular days (and **{day_cats['Special Event']:.1f}** during special events).
- **Scope Matters:** National holidays average **{loc_cats['National Holiday']:.1f}** and regional holidays average **{loc_cats['Regional Holiday']:.1f}**, compared to **{loc_cats['Non-Holiday']:.1f}** on non-holidays.

## 5. Sales Distribution Takeaways for Modeling
- **{metrics['dist']['zero_pct']:.2f}%** of store-family-day rows have zero sales, while the positive sales distribution is strongly right-skewed (Overall Median = **{metrics['dist']['median']:.1f}**, Overall Mean = **{metrics['dist']['mean']:.1f}**, 99th percentile = **{metrics['dist']['p99']:,.1f}**).
- Taking `log(1 + sales)` balances the wide spread of numbers, confirming that **RMSLE** and log-aware features will be valuable when we train our Machine Learning models in Stages 6–8.
"""
    (REPORTS_DIR / "business_insights_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    """Run all Stage 5 visualizations and write the business insights report."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading train_prepared.parquet...")
    train = pd.read_parquet(PROCESSED_DATA_DIR / "train_prepared.parquet")

    print("Generating Stage 5 polished visualizations...")
    metrics = {
        "trends": plot_overall_trends(train),
        "yearly": plot_monthly_and_yearly(train),
        "stores": plot_store_performance(train),
        "families": plot_family_performance(train),
        "promo": plot_promotion_effects(train),
        "holidays": plot_holiday_effects(train),
        "dist": plot_sales_distribution(train),
    }

    print("Writing business_insights_report.md...")
    write_business_report(metrics)

    print("Stage 5 complete! Generated 7 charts in reports/figures/ and business_insights_report.md in reports/.")


if __name__ == "__main__":
    main()
