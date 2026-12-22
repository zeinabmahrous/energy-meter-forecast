# Energy Meter Forecast: Streamlit app

This is step 08 of the project. It is a small web app that shows an hourly forecast of building energy use. You pick a meter, describe a building and a day, and the app asks the trained model for the 24 hourly values.

It does not train anything. It only uses what the rest of the team produced: Omar's trained models, Sohaila's evaluation and SHAP results, and Zeinab's figures and reports.

## Run it

From the project root:

```
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Then open `localhost:8501` in your browser.

You also need the trained models. They are not in the repo (data and models are never committed, see the main README), so ask Omar for the four files and put them in `models/`:

```
models/model_meter_0_electricity.joblib
models/model_meter_1_chilledwater.joblib
models/model_meter_2_steam.joblib
models/model_meter_3_hotwater.joblib
```

If a model file is missing, the app does not crash. It shows a yellow "Demo value, not a real prediction" banner and uses a rough made-up curve instead. Do not use those numbers for anything.

## Pages

- **Main**: what the project is, the dataset in numbers, and which parts of the pipeline the app found on disk.
- **Team**: who did which step.
- **Forecast**: the main page. 24 hour forecast, peak and daily total, estimated cost and CO2, an optional uncertainty range, and what the model relies on (SHAP).
- **Reports**: the team's figures and written reports (EDA, cleaning, modelling, evaluation and SHAP).

## What you enter

The sidebar asks for the meter type, the site, the building use, floor area, year built and floor count (both can be marked unknown), the date, and the weather (air and dew temperature, and optionally wind, cloud, rain and pressure).

Each meter has its own unit and the app never adds them together:

| Meter | Unit |
|---|---|
| Electricity | kWh |
| Chilled water | ton-hours |
| Steam | kBTU |
| Hot water | kBTU |

Each model only knows the sites and building uses it was trained on, so the site and use lists change with the meter. For example, steam only offers sites 6, 7, 9, 13, 14 and 15. These lists are read from `reports/model_manifest.json`.

## How it works

`app/forecast_service.py` does the work and has no screen code in it:

1. It builds a table of 24 rows, one per hour, with the 25 columns the models expect (the same ones `src/features.py` creates: hour and calendar features, `log_square_feet`, `cdh`, `hdh`, `temp_dew_diff` and so on).
2. It opens the model for the chosen meter, once, and keeps it in memory.
3. The model returns the forecast in the meter's own unit. The log transform is already inside Omar's pipelines, so the app does not apply it again.
4. The page then works out the peak hour, daily total, cost and CO2 from those 24 numbers.

`app/streamlit_app.py` is only the screen: layout, inputs and charts.

## How much to trust it

The models were tested on 290 buildings they never saw (Sohaila's evaluation). Electricity is the only meter that is reasonably accurate.

| Meter | RMSLE | Predictions within a factor of 2 |
|---|---|---|
| Electricity | 0.89 | 63% |
| Chilled water | 1.95 | 34% |
| Steam | 2.01 | 33% |
| Hot water | 2.17 | 13% |

The app shows these numbers under the forecast and warns when a meter is low confidence. The uncertainty range comes from the spread of the errors on those test buildings. It is wide for chilled water, steam and hot water.

Things to keep in mind:

- The test buildings are new, but they are at the same 16 sites the models were trained on. Accuracy at a completely new site has not been measured.
- The app uses one weather value for the whole day. The models were trained on weather that changes every hour, so the forecast is approximate.
- The SHAP chart describes the model in general, taken from a sample of test readings. It does not explain the exact inputs you typed.
- The dataset is American (ASHRAE Great Energy Predictor III, 2016), not Egyptian. Nothing here says anything about Egyptian buildings or tariffs.
- The tariff and the CO2 factor in the sidebar are numbers you can change. They are not from the dataset.
- "Preview with synthetic sample data" in the replay section is made up. It is not a real building.

## Tests

```
python -m pytest -q
```

`tests/test_app.py` checks the units, the 25 model columns, the cost and CO2 maths, the uncertainty range, and that every page and every meter loads without errors. It does not need the model files.

## Not done yet

- The app has not been deployed online.
- The forecast does not use a building's own past readings, so it is a forecast for a typical building of that type, not for one specific building.