# Health & Happiness Analytics

**Predictive quantification of global health and happiness** — an interactive machine learning dashboard built with Python and Streamlit.

**Author:** [Shravya Nanagiri](https://github.com/shravya-nanagiri-dev)

## Overview

This project analyzes multi-year country-level well-being data to explore drivers of happiness, train predictive models, segment countries by health outcomes, and forecast trends. It was developed as a B.Tech AI & Data Science capstone-style application combining data engineering, exploratory analysis, and several ML paradigms in one deployable UI.

## Features

- **Data pipeline** — cleaning, IQR outlier handling, normalization, and feature engineering
- **EDA** — top/bottom country rankings, distributions, correlation heatmaps, trend plots
- **Regression** — Lasso and Random Forest to predict `Happiness_Score` (MAE, RMSE, R²)
- **Classification** — Random Forest tier prediction with confusion matrix and classification report
- **Clustering** — K-Means and DBSCAN with PCA visualization and cluster profiles
- **Forecasting** — ARIMA time-series forecasts; optional LSTM (TensorFlow) for selected series

## Tech stack

| Layer | Tools |
|--------|--------|
| UI | Streamlit |
| Data | pandas, NumPy |
| ML | scikit-learn, statsmodels |
| Deep learning | TensorFlow / Keras (optional, for LSTM) |
| Viz | Matplotlib |

## Dataset

`world_happiness_data.csv` — panel data with 30+ features per country-year (GDP, social support, health expectancy, mental health, education, governance, lifestyle factors, etc.).

## Quick start

**Requirements:** Python 3.9+

```bash
git clone https://github.com/shravya-nanagiri-dev/health-happiness-analytics.git
cd health-happiness-analytics
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. The bundled dataset loads automatically; you can also upload a custom CSV from the sidebar.

**Optional — LSTM forecasting:** install TensorFlow (`pip install tensorflow`) and enable **Run LSTM Forecast** in the sidebar.

## Project structure

```
health-happiness-analytics/
├── app.py                      # Streamlit application
├── world_happiness_data.csv    # Dataset
├── requirements.txt
├── README.md
└── .gitignore
```

## License

This project is for academic and portfolio use.
