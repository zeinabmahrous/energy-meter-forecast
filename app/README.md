# Streamlit application (Step 08)

The dashboard is the part a visitor can actually use: pick a meter, a site, a building
type, a floor area and the weather, and it returns a 24-hour load profile with the
holdout error band, the peak hour, a cost/CO2 estimate under a flat or time-of-use
tariff, the SHAP drivers behind the meter's model, and the project figures.

## Run locally

```bash
streamlit run app/streamlit_app.py
```

Three pages: **Overview** (what the data is, what the models score), **Forecast**
(the 24-hour forecast and its uncertainty), **Reports** (every EDA, evaluation and
SHAP figure the project produced).

## How it gets its numbers

| It reads | For |
| --- | --- |
| `models/model_meter_{0..3}_*.joblib` | the four saved pipelines (committed, so the deployed app runs the real model) |
| `reports/model_manifest.json` | which sites and building uses each model accepts, plus its CV scores |
| `reports/evaluation_results.json` | holdout RMSLE, R² and the 10th/90th percentile error band |
| `reports/xai_summary.json` | per-meter SHAP importance shares |
| `reports/figures/`, `reports/*.md` | the Reports page |

If a pipeline is missing or fails to load, that meter falls back to an EDA-calibrated
demo forecast and the page says so in a banner. Nothing is silently faked.

## Deploy on Streamlit Community Cloud

1. Repository: `zeinabmahrous/energy-meter-forecast`, branch `main`.
2. **Main file path:** `app/streamlit_app.py`.
3. Dependencies come from `requirements.txt`; the theme from `.streamlit/config.toml`.
4. Deploy, then copy the public URL into the README and into the repository's
   **About** section.

The model files must be in the repository for the deployed app to run in real mode;
they are ~17 MB in total.
