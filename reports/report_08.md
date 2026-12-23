# Step 08 – Streamlit Application & Deployment

## Objective

Develop an interactive Streamlit dashboard to present the energy meter forecasting results and allow users to explore 24-hour energy consumption forecasts.

## Implemented Features

- Built a Streamlit application for energy meter forecasting (`app/streamlit_app.py`).
- Added user inputs for selecting meter type, site, building use, and forecast settings.
- Integrated the forecasting service (`app/forecast_service.py`) with the application.
- Added support for loading trained model pipelines from the `models/` directory.
- Implemented a clearly labeled demo fallback when trained models are unavailable.
- Integrated evaluation results, 80% uncertainty bands, SHAP feature importance, and project reports from the `reports/` directory.
- Added forecast visualization, counterfactual CSV replay, and reporting sections.

## Integration with Other Steps

- **Step 04:** Uses the feature engineering pipeline to prepare forecast input data.
- **Step 05:** Loads trained forecasting models (`models/model_meter_{0..3}_*.joblib`) and `reports/model_manifest.json`.
- **Step 06:** Loads holdout evaluation metrics and uncertainty intervals from `reports/evaluation_results.json`.
- **Step 07:** Displays SHAP feature importance from `reports/xai_summary.json` and figures in `reports/figures/`.

## How to Run

From the repository root:

```bash
streamlit run app/streamlit_app.py
```

## Status

The Streamlit application has been implemented and tested locally.
