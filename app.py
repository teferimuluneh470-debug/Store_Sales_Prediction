"""
Starter Streamlit entry point for the Store Sales Prediction System.

We will build out the full interactive dashboard in Stage 10 after
preparing the data and training/evaluating our machine learning models.
"""

import streamlit as st

from src.config import KAGGLE_FILES, RAW_DATA_DIR

st.set_page_config(
    page_title="Store Sales Prediction System",
    page_icon="📈",
    layout="wide",
)

st.title("Store Sales Prediction System")
st.info(
    "Stage 1 Setup is complete! Next steps: add the Kaggle dataset to "
    "`data/raw/`, explore the data, train ML models, and build the full "
    "forecasting dashboard here in Stage 10."
)

st.subheader("Expected Dataset Files in `data/raw/`")
for filename in KAGGLE_FILES:
    exists = (RAW_DATA_DIR / filename).exists()
    status = "Found" if exists else "Waiting for download"
    st.write(f"- `{filename}`: **{status}**")
