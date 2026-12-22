````
# Streamlit Application (Step 08)

## Local run

From the repository root:

streamlit run app/streamlit_app.py
````

The dashboard provides a 24-hour energy meter forecast.

The app automatically looks for trained model pipelines in the `models/` directory. If the expected model file is missing or cannot be loaded, it uses an EDA-calibrated demo forecast and labels it clearly as demo output.

### **Expected model filenames**

- `model_meter_0_electricity.joblib`
- `model_meter_1_chilledwater.joblib`
- `model_meter_2_steam.joblib`
- `model_meter_3_hotwater.joblib`

## **Streamlit Community Cloud**

1. Push your branch and open a PR to `main`.
2. Set the **Main file path** to `app/streamlit_app.py`.
3. Dependencies are read from `requirements.txt`.
4. Theme settings are configured in `.streamlit/config.toml`.

Make sure the required model and report files are available in the deployment environment.

## **Team integration**

The Streamlit app integrates the work from other project steps:

- **Step 04 – Feature Engineering:** `build_24h_feature_frame()` creates the 24-hour feature data using the schema from `src/features.py`.
- **Step 05 – Models (Omar):** The app loads trained pipelines from `models/` using the expected filenames listed above.
- **Step 06 – Evaluation (Sohaila):** The app reads evaluation results from `reports/evaluation_results.json`.
- **Step 07 – Explainable AI (Sohaila):** The app reads feature importance summaries from `reports/xai_summary.json`.
- **EDA reports and figures:** The app reads reports and figures from the `reports/` directory, including `reports/figures/`.

The app also reads `reports/model_manifest.json` to obtain supported sites, building uses, and cross-validation metrics for each meter.

The `models/` directory should contain the required trained model files before running the app in trained-model mode.

```
```