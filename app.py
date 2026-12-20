


from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

from src.config import RAW_DATA_DIR
from src.model_training import predict_recursive_horizon


# ---------------------------------------
# PROJECT PATHS
# ---------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
DEPLOYMENT_DIR = PROJECT_ROOT / "deployment_data"


# ---------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------

st.set_page_config(
    page_title="Store Sales Prediction System",
    page_icon="📈",
    layout="wide"
)


# ---------------------------------------
# LOAD DEPLOYMENT FILES
# ---------------------------------------

@st.cache_data
def load_metadata():
    path = DEPLOYMENT_DIR / "model_metadata.json"

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def load_model():
    path = DEPLOYMENT_DIR / "hist_gradient_boosting.joblib"
    return joblib.load(path)


@st.cache_data
def load_forecast_data():
    history = pd.read_parquet(
        DEPLOYMENT_DIR / "history_28_days.parquet"
    )

    test = pd.read_parquet(
        DEPLOYMENT_DIR / "test_features.parquet"
    )

    return history, test


@st.cache_data
def generate_forecasts():
    metadata = load_metadata()
    model = load_model()
    history, test = load_forecast_data()

    feature_cols = metadata["feature_cols"]

    missing = [
        col for col in feature_cols
        if col not in test.columns
    ]

    if missing:
        raise ValueError(
            f"Missing model features: {missing}"
        )

    predictions = predict_recursive_horizon(
        model=model,
        horizon_df=test,
        history_df=history,
        feature_cols=feature_cols,
        predicts_log=True,
    )

    return predictions


# ---------------------------------------
# DASHBOARD HEADER
# ---------------------------------------

st.title("📈 Store Sales Prediction System")

st.markdown("""
Welcome to the Store Sales Prediction Dashboard.

Explore the trained machine learning model,
generate sales predictions, and analyze forecast results.
""")

st.divider()


# ---------------------------------------
# PROJECT OVERVIEW
# ---------------------------------------

st.header("📊 Project Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Project", "Store Sales")

with col2:
    st.metric("Machine Learning", "Available")

with col3:
    st.metric("Dashboard", "Running")

st.divider()


# ---------------------------------------
# DATASET INFORMATION
# ---------------------------------------

st.header("📁 Dataset Information")

raw_dir = Path(RAW_DATA_DIR)

if raw_dir.exists():
    csv_files = sorted(raw_dir.glob("*.csv"))

    st.write("Number of CSV files:", len(csv_files))

    if csv_files:
        st.success("Dataset files found successfully.")

        st.dataframe(
            {"Dataset files": [file.name for file in csv_files]},
            width="stretch"
        )
    else:
        st.info("No raw CSV files are included.")

else:
    st.info(
        "Raw CSV files are not included in this deployment. "
        "Prepared forecasting data is used instead."
    )

st.divider()


# ---------------------------------------
# MACHINE LEARNING MODEL
# ---------------------------------------

st.header("🤖 Machine Learning Model")

metadata_path = DEPLOYMENT_DIR / "model_metadata.json"
model_path = DEPLOYMENT_DIR / "hist_gradient_boosting.joblib"

if metadata_path.exists() and model_path.exists():

    metadata = load_metadata()

    st.success("HistGradientBoosting model is available.")

    st.write("Best model:", metadata["best_model_name"])
    st.write("Number of model features:", len(metadata["feature_cols"]))

else:
    st.error("Deployment model files are missing.")

st.divider()


# ---------------------------------------
# SALES FORECAST
# ---------------------------------------

st.header("🔮 Sales Forecast")

st.info(
    "This dashboard demonstrates predictions for the "
    "Kaggle test period: August 16–31, 2017. "
    "These are historical benchmark forecasts, not live "
    "predictions for today's dates."
)

if st.button("Generate Sales Forecast", type="primary"):

    try:
        with st.spinner("Generating sales predictions..."):
            forecast_df = generate_forecasts()

        st.session_state["forecast_df"] = forecast_df

        st.success("Sales predictions generated successfully!")

    except Exception as error:
        st.error(f"Forecast generation failed: {error}")


# ---------------------------------------
# FORECAST RESULTS
# ---------------------------------------

if "forecast_df" in st.session_state:

    forecast_df = st.session_state["forecast_df"].copy()

    forecast_df["date"] = pd.to_datetime(forecast_df["date"])

    daily_forecast = (
        forecast_df.groupby("date")["predicted_sales"]
        .sum()
        .reset_index()
    )

    total_sales = forecast_df["predicted_sales"].sum()
    average_sales = forecast_df["predicted_sales"].mean()

    highest_day = daily_forecast.loc[
        daily_forecast["predicted_sales"].idxmax()
    ]

    st.subheader("📊 Forecast Summary")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Predicted Sales",
            f"{total_sales:,.2f}"
        )

    with col2:
        st.metric(
            "Average Sales per Store-Family-Day",
            f"{average_sales:,.2f}"
        )

    with col3:
        st.metric(
            "Forecast Records",
            f"{len(forecast_df):,}"
        )

    st.divider()

    st.subheader("📈 Daily Sales Forecast")

    st.line_chart(
        daily_forecast.set_index("date"),
        width="stretch"
    )

    st.write(
        "Highest predicted sales day:",
        highest_day["date"].strftime("%Y-%m-%d")
    )

    st.metric(
        "Sales on Highest Forecast Day",
        f"{highest_day['predicted_sales']:,.2f}"
    )

    st.divider()

    # ---------------------------------------
    # INTERACTIVE FILTERS
    # ---------------------------------------

    st.subheader("🏬 Filter Forecast Results")

    store_numbers = sorted(
        forecast_df["store_nbr"].unique().tolist()
    )

    selected_store = st.selectbox(
        "Select a store",
        ["All Stores"] + store_numbers
    )

    filtered_df = forecast_df.copy()

    if selected_store != "All Stores":
        filtered_df = filtered_df[
            filtered_df["store_nbr"] == selected_store
        ]

    families = sorted(
        filtered_df["family"].unique().tolist()
    )

    selected_family = st.selectbox(
        "Select product family",
        ["All Families"] + families
    )

    if selected_family != "All Families":
        filtered_df = filtered_df[
            filtered_df["family"] == selected_family
        ]

    st.write("Filtered forecast records:", len(filtered_df))

    st.dataframe(
        filtered_df,
        width="stretch",
        hide_index=True
    )

    # ---------------------------------------
    # DOWNLOAD FORECAST
    # ---------------------------------------

    csv_data = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Forecast CSV",
        data=csv_data,
        file_name="store_sales_forecast.csv",
        mime="text/csv"
    )

st.divider()


# ---------------------------------------
# PROJECT REPORTS
# ---------------------------------------

st.header("📑 Project Reports")

report_dir = PROJECT_ROOT / "reports"

if report_dir.exists():

    report_files = sorted(
        file.name
        for file in report_dir.rglob("*")
        if file.is_file()
    )

    if report_files:
        st.write("Available reports and project outputs:")

        for filename in report_files:
            st.write("- " + filename)

    else:
        st.info("No report files found.")

else:
    st.warning("Reports folder not found.")


# ---------------------------------------
# FOOTER
# ---------------------------------------

st.divider()

st.caption(
    "Store Sales Prediction Project | "
    "Machine Learning and Data Science"
)
