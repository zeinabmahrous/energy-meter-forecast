# Energy Meter Forecast (ASHRAE)

Forecasting building energy consumption from hourly smart-meter data, and explaining what drives it.

![The Forecast page running on the four committed pipelines: a 24-hour load profile with the 80% error band from the holdout buildings](docs/screenshot-forecast.png)

![Architecture: from the raw Kaggle CSVs to the Streamlit dashboard](docs/architecture.png)

*The diagram is the path the code actually takes: `src/data.py` cleans and converts the readings, `src/features.py` builds the 25 features, `src/train.py` fits one pipeline per meter, `src/evaluate.py` and `src/explain.py` score and explain them on the holdout buildings, and `app/` serves them. The screenshot is the dashboard running locally on the committed pipelines.*

## Problem

Buildings take a large share of a country's electricity, and it is peak demand that forces expensive supply-side fixes. The ASHRAE competition frames the same problem as **counterfactual estimation**: estimate what a building *would* have consumed without the efficiency measures it received. That is exactly what pay-for-performance contracts need in order to price the savings.

## Research question

How accurately can we forecast building energy consumption while generalising to buildings the model has never seen, and how much of the variation is temperature-driven cooling demand?

## Dataset

[ASHRAE Great Energy Predictor III](https://www.kaggle.com/c/ashrae-energy-prediction): hourly meter readings from **1,449 buildings across 16 sites for the whole of 2016**, in four meter types (electricity, chilled water, steam, hot water), joined with building metadata and local weather.

The data is **not** stored in this repository. It is large and it is subject to the competition rules, which forbid redistribution. See `data/README.md`.

| File | Rows | Grain |
| --- | --- | --- |
| `train.csv` | 20,216,100 | one building x meter x hour |
| `building_metadata.csv` | 1,449 | one row per building |
| `weather_train.csv` | 139,773 | one site x hour |

## Metrics

- **RMSLE**, the competition metric. It is why the target is modelled as `log1p(meter_reading)`.
- **RMSE** and **MAE** in kWh after unit conversion, reported per meter type.

## Units

Meter readings are **not** one physical quantity, and must never be summed across meters:

| Code | Meter | Unit |
| --- | --- | --- |
| 0 | electricity | kWh, except site 0 which arrives in kBTU |
| 1 | chilledwater | ton-hours |
| 2 | steam | kBTU |
| 3 | hotwater | kBTU |

Site 0 electricity is converted to kWh (multiply by **0.2931**) before training and before reporting any number. That conversion touches 908,409 readings.

## Validation

- Group split by `building_id`, so the score reflects generalisation to unseen buildings.
- There is no time-based split here: the evaluation is by building, and the holdout covers every hour of 2016 for the 290 buildings the models never saw.
- Random splits are forbidden here: they leak future readings into training.
- Weather is shifted to local time per site **before** the merge, because weather arrives in GMT and meter readings are local. Verified, not assumed: after the shift all sixteen sites peak between 14:00 and 16:00, against a nine-hour spread before it.

## Evaluation note

`test.csv` has no target, so every score reported in this repository comes from a validation split of `train.csv`. Those numbers are **not** comparable with the Kaggle leaderboard.

## Course requirements mapping

| Requirement | Where it lives | Status |
| --- | --- | --- |
| 01 Problem definition and data understanding | `notebooks/01_problem_and_data.ipynb`, `reports/report_01_03.md` | Done |
| 02 Data cleaning | `notebooks/02_cleaning.ipynb`, `src/data.py`, `reports/data_report.md` | Done |
| 03 EDA | `notebooks/03_eda.ipynb`, `reports/eda_findings.md`, `reports/figures/` | Done |
| 04 Preprocessing | `src/features.py`, `reports/building_split.json`, `reports/feature_ablation.json` | Done |
| 05 Models | `src/train.py`, `notebooks/04_modeling.ipynb`, `reports/report_04_05.md` | Done |
| 06 Evaluation | `src/holdout.py`, `src/evaluate.py`, `reports/evaluation_results.json`, `reports/report_06_07.md` | Done |
| 07 Explainable AI | `src/explain.py`, `reports/xai_summary.json`, `reports/report_06_07.md` | Done |
| 08 Application and deployment | `app/streamlit_app.py`, `app/forecast_service.py`, `reports/report_08.md` | Done |

The full combined written report is in [`reports/final_report.md`](reports/final_report.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `data/raw/` | Downloaded CSVs (not tracked) |
| `data/processed/` | Cleaned train and holdout parquets (not tracked) |
| `models/` | Saved per-meter `.joblib` pipelines (committed, so the demo runs the real model) |
| `notebooks/` | Problem definition, cleaning, EDA, and modelling notebooks |
| `src/` | Reusable modules: config, data cleaning, reporting, features, training, holdout, evaluation, XAI |
| `app/` | Streamlit forecasting dashboard and service adapter |
| `tests/` | Unit and app smoke tests |
| `reports/` | Figures, JSON/CSV metrics, section reports, and `final_report.md` |

```
energy-meter-forecast/
├── app/
│   ├── streamlit_app.py        Streamlit dashboard
│   ├── forecast_service.py     Model loading, feature alignment, KPIs & replay
│   └── README.md
├── data/{raw,processed}/
├── models/
├── notebooks/
│   ├── 01_problem_and_data.ipynb
│   ├── 02_cleaning.ipynb
│   ├── 03_eda.ipynb
│   └── 04_modeling.ipynb
├── reports/
│   ├── figures/                EDA, modelling, evaluation & SHAP plots
│   ├── data_report.md          generated by 02
│   ├── eda_findings.md         generated by 03
│   ├── report_01_03.md         Steps 01–03 draft
│   ├── report_04_05.md         Steps 04–05 draft
│   ├── report_06_07.md         Steps 06–07 draft
│   ├── report_08.md            Step 08 summary
│   └── final_report.md         Combined final report (Steps 01–08)
├── src/
│   ├── config.py               shared constants and paths
│   ├── data.py                 loading, unit conversion, cleaning, time alignment
│   ├── report.py               renders data_report.md from the cleaning log
│   ├── features.py             feature engineering & fold-safe sklearn preprocessors
│   ├── train.py                5-fold GroupKFold benchmarks, tuning & pipeline export
│   ├── holdout.py              builds cleaned 290-building holdout parquet
│   ├── evaluate.py             Step 06 holdout evaluation, error analysis & figures
│   └── explain.py              Step 07 global & local SHAP explanations
├── tests/
│   ├── test_smoke.py
│   ├── test_data.py
│   ├── test_features.py
│   ├── test_train.py
│   └── test_app.py
├── requirements.txt
├── requirements-dev.txt
├── LICENSE
└── README.md
```

## Results

Cleaning, as measured on the full table:

- **20,216,100** raw rows to **19,746,594** rows in the cleaned table (97.68% of raw), 19 columns.
- **0** duplicate keys, **0** negative readings.
- **908,409** site 0 electricity readings converted from kBTU to kWh.
- **469,506** electricity rows sat in zero-runs of 24 hours or more and were removed as outages. The rule is robust: the count moves only from 2.48% at a 12-hour threshold to 2.02% at 168 hours.
- **89,728** statistical outliers flagged and **kept**.
- Target skewness falls from **104.81** to **-0.28** under `log1p`.

EDA, in the order the findings matter:

- Consumption is concentrated, but very unevenly by meter: the ten largest building series hold 93.9% of the steam total, 57.9% of hot water, 34.3% of chilled water and only 13.5% of electricity, so RMSE and MAE are dominated by a handful of series and are always reported next to RMSLE.
- Chilled water is seasonal (0.29x in January, 1.96x in August of its own average). Hot water and steam are seasonal in the opposite direction. Electricity is nearly flat, 0.94x to 1.07x.
- Cooling responds to heat: chilled water runs at **3.10x** its mild-weather level (10-18 C) above 26 C at hot sites and **3.16x** elsewhere. Electricity responds far more weakly, **1.13x** at hot sites against **1.33x** elsewhere. Both figures are measured after the weather was aligned to local time; before the shift the cooling response looked like 2.31x, which is how much a 4-to-7 hour clock error flattens a real relationship.
- Weekends run at about 84% of the weekday electricity level, and the effect is meter-specific.
- Some sites share a weather station (0 and 8, 7 and 11), and some weather columns do not exist for whole sites, so they cannot be interpolated.
- Zero rates run from 4.4% on electricity to 26.9% on hot water, and they follow the season, which is why zeros are modelled rather than deleted.

Modelling, holdout evaluation (290 untouched unseen buildings, 4.05M hourly rows), and SHAP explainability:

- **Feature engineering (5-fold GroupKFold Ridge ablation):** engineered calendar/cyclical, `log_square_feet`, and `cdh`/`hdh`/`temp_dew_diff` features reduced RMSLE on all four meters (`-0.1435` electricity, `-0.0420` chilled water, `-0.0420` steam, `-0.0524` hot water).
- **Controlled experiments:** training on `log1p(meter_reading)` decisively beat native-scale training across every meter and model; keeping flagged outliers in training folds had negligible impact on validation error.

| Meter (unit) | Selected model | CV RMSLE | Holdout RMSLE | Holdout MAE | Holdout R² | Within 2× | Top SHAP drivers |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| electricity (kWh) | Tuned RF | 0.929 | **0.893** | 90.3 | 0.394 | 63.2% | `log_square_feet` (61.6%), `primary_use` (9.6%), `site_id` (8.5%) |
| chilledwater (ton-hr) | Default RF | 1.833 | 1.946 | 872.4 | -0.001 | 34.0% | `site_id` (19.4%), `log_square_feet` (18.9%), `air_temperature` (11.2%) |
| steam (kBTU) | Tuned Ridge (`alpha=10,000`) | 2.292 | 2.010 | 985.6 | 0.159 | 32.8% | `site_id` (19.6%), `log_square_feet` (17.7%), `hdh` (7.8%) |
| hotwater (kBTU) | Tuned RF | 2.147 | 2.173 | 234.9 | 0.083 | 13.1% | `site_id` (20.8%), `log_square_feet` (17.4%), `hdh` (10.1%) |

Every number in that table can be traced to a file: holdout scores and the within-2x share are in `reports/evaluation_summary.csv` and `reports/evaluation_results.json`, cross-validation scores in `reports/model_manifest.json`, and the SHAP shares in `reports/xai_summary.json`. Holdout scores closely track 5-fold CV scores, confirming generalization without leakage. Electricity achieves practical accuracy (63.2% within a factor of 2); chilled water, steam, and hot water have wide empirical 80% error bands and are flagged as low-confidence estimates in the dashboard. Full analysis is in [`reports/final_report.md`](reports/final_report.md).

## Three decisions worth defending

1. **Outliers flagged, not dropped.** Test data contains spikes too; removing them flatters the score without improving the model.
2. **Electricity outage zero-runs removed, other zeros kept.** A building does not draw exactly zero electricity for a day. It does draw zero chilled water in winter.
3. **Weather shifted to local time per site before the merge.** A 4-to-7 hour misalignment would turn temperature into noise while validation error still looked plausible.

## How to run

```bash
git clone <repo-url>
cd energy-meter-forecast
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

Download the data (see `data/README.md`), put the three CSV files in `data/raw/`, then run the pipeline in order:

1. **Notebooks (Steps 01–05):** run `01_problem_and_data.ipynb`, `02_cleaning.ipynb`, `03_eda.ipynb`, and `04_modeling.ipynb`.
   - Notebook 02 writes `data/processed/train_clean.parquet`, `reports/cleaning_log.json`, and `reports/data_report.md`.
   - Notebook 03 writes `reports/eda_findings.md` and figures under `reports/figures/`.
   - To train and export all four final pipelines (`models/model_meter_{0..3}_*.joblib`) and `reports/model_manifest.json`:
     ```bash
     python -c "from src.train import fit_and_save_final_models; fit_and_save_final_models()"
     ```
2. **Holdout evaluation & SHAP (Steps 06–07):**
   ```bash
   python -m src.holdout
   python -m src.evaluate
   python -m src.explain
   ```
3. **Streamlit dashboard (Step 08):**
   ```bash
   streamlit run app/streamlit_app.py
   ```
   *(Automatically loads trained pipelines from `models/` and evaluation/SHAP summaries from `reports/`, falling back to a labeled demo mode if model files are absent.)*
4. **Tests:**
   ```bash
   pytest -q
   ```

## Contributing

- Nobody pushes to `main`. Every change goes through a branch and a pull request, reviewed by a teammate.
- Branch names describe the work: `feature/eda`, `feature/lgbm-model`, `fix/units`.
- Commit messages say what changed: `Add lag features for hourly consumption`, not `update`.
- Notebook outputs are stripped before committing (`nbstripout`).
- Code that matters moves out of notebooks into `src/`.
- Random seeds are fixed so results reproduce.
- Raw data is never committed. The four trained pipelines are committed, because the public demo needs them to run the real model instead of the demo fallback.

## License

MIT. See `LICENSE`.

## Citation

Howard, Balbach, Miller, Haberl, Gowri, Dane. *ASHRAE - Great Energy Predictor III*. Kaggle, 2019.

## Team

| Name | Responsibility | Status |
| --- | --- | --- |
| Zeinab Mahrous | 01 Problem and data understanding, 02 Cleaning, 03 EDA | Done |
| Omar Hossam | 04 Preprocessing, 05 Models | Done |
| Sohaila Mohamed | 06 Evaluation, 07 Explainable AI | Done |
| Rania Ahmed | 08 Application and deployment | Done |
