# Step 08 – Streamlit Application & Deployment

## Objective

Develop an interactive Streamlit dashboard to present the energy meter forecasting results and allow users to explore 24-hour energy consumption forecasts.

## Implemented Features

- Built a Streamlit application for energy meter forecasting.
- Added user inputs for selecting meter type, site, building use, and forecast settings.
- Integrated the forecasting service with the application.
- Added support for loading trained model pipelines from the `models/` directory.
- Implemented a clearly labeled demo fallback when trained models are unavailable.
- Integrated evaluation results and model information from the `reports/` directory.
- Added forecast visualization and reporting sections.

## Integration with Other Steps

- **Step 04:** Uses the feature engineering pipeline to prepare forecast input data.
- **Step 05:** Loads trained forecasting models.
- **Step 06:** Uses model evaluation results.
- **Step 07:** Integrates explainability information.

## How to Run

From the repository root:

```bash
streamlit run app/streamlit_app.py

-> Status

The Streamlit application has been implemented and tested locally.