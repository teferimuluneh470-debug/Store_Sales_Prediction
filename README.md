# Store Sales Prediction Using Machine Learning

## 1. Project Overview

This project focuses on predicting daily store sales using Machine Learning and historical sales data.

The goal is to build a forecasting system that helps businesses understand sales patterns, estimate future demand, and make better business decisions.

The project uses Python and Machine Learning techniques to analyze historical sales data and generate sales predictions.

## 2. Business Problem

Retail businesses need accurate sales forecasts to:

- Plan inventory and stock levels.
- Understand customer purchasing patterns.
- Improve business planning.
- Reduce overstocking and shortages.
- Support better decision-making.

This project uses historical sales information to address this forecasting problem.

## 3. Dataset

The dataset comes from the Kaggle Store Sales - Time Series Forecasting competition.

The project uses these datasets:

- `train.csv` — Historical training sales.
- `test.csv` — Data for forecasting.
- `stores.csv` — Store information.
- `oil.csv` — Daily oil prices.
- `holidays_events.csv` — Holiday and event information.
- `transactions.csv` — Store transaction information.
- `sample_submission.csv` — Required submission format.

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook

## 5. Project Workflow

### Data Collection
Collected and organized the seven Kaggle CSV files.

### Data Exploration (EDA)
Analyzed sales patterns, dataset characteristics, trends, and relationships using statistical summaries and visualizations.

### Data Preprocessing
Prepared the datasets for analysis and machine learning.

### Feature Engineering
Created 41 leak-free model features, including calendar, store, product-family, and historical information.

Used time-based validation to avoid data leakage.

### Model Training
Developed and evaluated forecasting models, including:

- Lag-28 baseline
- Decision Tree
- Random Forest
- HistGradientBoosting

### Model Evaluation
Evaluated model performance using RMSLE and additional prediction diagnostics.

The initial Lag-28 baseline achieved an RMSLE of 0.6274, while the Decision Tree achieved 0.4583 on the validation data.

See `reports/model_evaluation_report.md` for the detailed evaluation results.

## 6. Project Structure

```text
Store_Sales_Prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── notebooks/
├── reports/
│   └── figures/
│
├── src/
├── tests/
├── app.py
├── requirements.txt
├── submission.csv
└── README.md
```

## 7. Installation

Clone the repository:

```bash
git clone https://github.com/teferimuluneh470-debug/Store_Sales_Prediction.git
```

Move into the project directory:

```bash
cd Store_Sales_Prediction
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 8. Run the Application

If using the Streamlit application:

```bash
streamlit run app.py
```

## 9. Model Evaluation

The project uses time-based validation and RMSLE to evaluate forecasting performance.

Detailed results, visualizations, and evaluation tables are available in the `reports/` directory.

## 10. Kaggle Submission

The project includes `submission.csv`, prepared using the competition's required ID and sales columns.

## 11. Future Improvements

- Improve forecasting accuracy.
- Experiment with additional time-series models.
- Enhance the Streamlit dashboard.
- Add more interactive visualizations.
- Monitor model performance over time.

## 12. Author

**Teferi Mulu**

GitHub: [@teferimuluneh470-debug](https://github.com/teferimuluneh470-debug)

---

*This project was developed as a practical Machine Learning and Data Science portfolio project.*