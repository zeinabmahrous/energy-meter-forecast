# Push this copy to GitHub, then deploy it

This folder is the repository with the review fixes applied. It has no `.git` folder, so copy it
into a fresh clone rather than initialising a new repository: that keeps the project's history.

## 1. Put the four model files in `models/`

The four pipelines are delivered separately from this archive. Copy them into `models/` under
exactly these names:

```
models/model_meter_0_electricity.joblib
models/model_meter_1_chilledwater.joblib
models/model_meter_2_steam.joblib
models/model_meter_3_hotwater.joblib
```

`.gitignore` is already set to ignore everything in `models/` except those four files.

## 2. Push it

```bash
git clone https://github.com/zeinabmahrous/energy-meter-forecast.git
cd energy-meter-forecast
cp -r /path/to/this/folder/. .        # Windows: robocopy "C:\path\to\this\folder" . /E
git checkout -b polish/repo-and-demo
git add -A
git status                            # the four .joblib files and the edited files, nothing else
git commit -m "Polish README, CI and dashboard; ship the four pipelines so the demo runs the real model"
git push -u origin polish/repo-and-demo
```

Then open the pull request and merge it. If you are merging without review this time, push the
branch straight to `main` instead:

```bash
git push origin polish/repo-and-demo:main
```

## 3. Deploy on Streamlit Community Cloud

1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. **Create app** > **Deploy a public app from GitHub**.
3. Repository: `zeinabmahrous/energy-meter-forecast`. Branch: `main`.
   Main file path: `app/streamlit_app.py`.
4. **Advanced settings** > Python version **3.11** (matches `.python-version` and the pinned
   requirements).
5. Deploy. The first build takes a few minutes because it installs the pinned requirements.
6. Open the app, go to **Forecast**. The banner must be green: *Live Model Connected*.
   If it is yellow (*Demo mode*), the pipelines did not load. Open **Manage app** > logs, look for
   a `[MODEL ERROR]` line, and fix that before sharing the link.

## 4. Two small edits that make the link look finished

- In `README.md`, replace the commented line near the top with your real URL:

  ```
  **Live demo:** https://<your-app>.streamlit.app
  ```

- On the repository page, **About** (top right, gear icon):
  - Description: *Hourly building energy forecasting on the ASHRAE dataset, with a Streamlit dashboard and SHAP explanations.*
  - Website: your Streamlit URL.
  - Topics: `machine-learning`, `time-series-forecasting`, `energy`, `ashrae`, `streamlit`, `shap`, `python`.
  - Upload `docs/screenshot.png` as the social preview image.

## 5. Check the deploy once, before you post

- Forecast page: green banner, a chart with a blue uncertainty band, and the accuracy line
  "Final test on 283 unseen buildings: RMSLE 0.89 · R² 0.39 · 63% of estimates within a factor of 2".
- Reports page: the figures load.
- Team page: four names, unchanged.
