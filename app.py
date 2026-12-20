
from pathlib import Path

import streamlit as st

from src.config import RAW_DATA_DIR

# ---------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------

st.set_page_config(
    page_title="Store Sales Prediction System",
    page_icon="📈",
    layout="wide"
)

# ---------------------------------------
# DASHBOARD HEADER
# ---------------------------------------

st.title("📈 Store Sales Prediction System")

st.markdown("""
Welcome to the Store Sales Prediction Dashboard.

Analyze store sales data, explore machine learning models,
and prepare sales forecasts.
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
            {
                "Dataset files": [
                    file.name for file in csv_files
                ]
            },
            use_container_width=True
        )
    else:
        st.warning("No CSV files found in the raw data folder.")
else:
    st.error("Raw data directory does not exist.")

st.divider()

# ---------------------------------------
# MACHINE LEARNING MODELS
# ---------------------------------------

st.header("🤖 Machine Learning Models")

model_dir = Path("models")

if model_dir.exists():
    model_files = sorted(
        file.name for file in model_dir.iterdir()
        if file.is_file()
    )

    if model_files:
        st.success("Saved model files found.")

        st.write("Available model files:")

        for filename in model_files:
            st.write("- " + filename)
    else:
        st.warning("No saved model files found.")
else:
    st.warning("Models folder not found.")

st.divider()

# ---------------------------------------
# PROJECT REPORTS
# ---------------------------------------

st.header("📑 Project Reports")

report_dir = Path("reports")

if report_dir.exists():
    report_files = sorted(
        file.name for file in report_dir.rglob("*")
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
