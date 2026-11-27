# Customer Analytics Platform

Interactive churn analytics and prediction on the IBM Telco Customer Churn dataset (7,043 customers).

**Stack:** Pandas · scikit-learn · Plotly · Streamlit

## Features
- Data cleaning and feature engineering pipeline
- Filter-driven KPI cards and 7 business-question charts
- Logistic Regression churn model (ROC-AUC 0.83) with live risk scoring
- Leakage-aware modelling: IBM's `Churn Score` and `Churn Reason` are excluded from features

## Run
pip install -r requirements.txt
python -m src.model
streamlit run app.py

## Key findings
- 26.5% of customers churned, accounting for ~30% of monthly recurring revenue
- Month-to-month contracts churn at 42.7% vs 2.8% for two-year contracts
- Nearly half (47%) of customers in their first year churn
- Electronic check users churn at 45% vs ~15-19% for other payment methods
- Fiber optic customers churn at 42% vs 19% for DSL