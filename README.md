# Energy Meter Forecast

Hourly energy forecasting for 1,449 commercial buildings, built to answer the question an energy-efficiency contract actually asks: **what would this building have consumed if we had not changed it?**

[![tests](https://github.com/zeinabmahrous/energy-meter-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/zeinabmahrous/energy-meter-forecast/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11-blue)

<!-- After deploying on Streamlit Community Cloud, add one line here:
**Live demo:** https://<your-app>.streamlit.app -->

**Full report:** [`reports/final_report.md`](reports/final_report.md)

![The dashboard running locally: EDA and model reports](docs/screenshot.png)

## The problem

Buildings are a large share of a country's electricity use, and the cost is concentrated in peak hours, which is what forces expensive supply-side capacity. Efficiency investment is priced against a counterfactual, and that counterfactual has to come from a model. So forecast accuracy here is a financial question, not only an engineering one.

The data is the [ASHRAE Great Energy Predictor III](https://www.kaggle.com/c/ashrae-energy-prediction) competition: hourly meter readings from **1,449 buildings at 16 sites for the whole of 2016**, in four meter types (electricity, chilled water, steam, hot water), joined to building metadata and local weather. 20,216,100 rows, 19,746,594 after cleaning.

The motivating case is Egypt's load-shedding and LNG-import bill, but the dataset is American, so nothing here transfers to Egyptian building stock or tariffs. That is stated as a limitation, not glossed over.

## Results

One model per meter, scored on **290 buildings the models never saw** (4,050,405 hourly rows), with a group split by `building_id`. All figures come from `reports/evaluation_summary.csv` and `reports/evaluation_results.json`.

| Meter (unit) | Model | Holdout RMSLE | Holdout MAE | Holdout R² | Within a factor of 2 |
| --- | --- | ---: | ---: | ---: | ---: |
| electricity (kWh) | tuned random forest | **0.893** | 90.3 | 0.394 | **63.2%** |
| chilled water (ton-hours) | default random forest | 1.946 | 872.4 | -0.001 | 34.0% |
| steam (kBTU) | tuned ridge | 2.010 | 985.6 | 0.159 | 32.8% |
| hot water (kBTU) | tuned random forest | 2.173 | 234.9 | 0.083 | 13.1% |

Read that table honestly:

- **Electricity works.** Two out of three estimates land within a factor of two on buildings the model has never seen, from size, building type, site and weather alone.
- **The three thermal meters do not work well.** Chilled water, steam and hot water have R² near zero and error bands so wide that a single estimate is only an order of magnitude. The causes are visible in the error analysis: 15.7% of chilled-water and 26.9% of hot-water readings are exactly zero (the plant is off), and a model that only sees size, weather and time of day cannot know that.
- **No number here is comparable to the Kaggle leaderboard.** `test.csv` has no target, so every score is a holdout split of `train.csv`; the leaderboard is scored on a later, unseen period.

The dashboard shows the holdout error band next to each forecast and labels the thermal meters as low confidence. That is the honest version of the product.

## One finding worth reading

Weather timestamps are GMT; meter readings are local. A naive merge silently misaligns them by 4 to 7 hours per site, and the model still trains and still produces plausible validation error. Shifting each site to local time before the merge changes the measured cooling response from **2.31x** to **3.10x** at hot sites, and after the shift all sixteen sites peak between 14:00 and 16:00 instead of spread across nine hours (`reports/cleaning_log.json`, `tz_check`; `reports/figures/06_time_alignment.png`).

## What was built

| Stage | Artefact |
| --- | --- |
| 01 Problem and data understanding | `notebooks/01_problem_and_data.ipynb` |
| 02 Cleaning | `notebooks/02_cleaning.ipynb`, `src/data.py`, `reports/data_report.md` |
| 03 Exploratory analysis | `notebooks/03_eda.ipynb`, `reports/eda_findings.md`, `reports/figures/` |
| 04 Preprocessing | `src/features.py`, fold-safe sklearn preprocessors, `reports/building_split.json` |
| 05 Models | `src/train.py`, `notebooks/04_modeling.ipynb`, `reports/model_manifest.json` |
| 06 Evaluation | `src/holdout.py`, `src/evaluate.py`, `reports/evaluation_results.json` |
| 07 Explainable AI | `src/explain.py`, `reports/xai_summary.json`, SHAP plots in `reports/figures/` |
| 08 Application | `app/streamlit_app.py`, `app/forecast_service.py` |

## What this project does not claim

- It is not a causal model. Temperature response is an association, confounded by season, occupancy and building type.
- It does not generalise to a brand-new **site**. `site_id` is a top-three SHAP driver for three of four meters (`reports/xai_summary.json`), so the model partly learns "which site is this". Accuracy at an unseen site is unmeasured.
- It does not model a building's own history: no lags, no rolling means, because a new building has none. That is the deliberate framing (generalise to unseen buildings), and it is also the main ceiling on accuracy.
- LightGBM, lag features and per-building normalisation were scoped out. They are the obvious next step, not a hidden result.

## How to run

```bash
git clone https://github.com/zeinabmahrous/energy-meter-forecast.git
cd energy-meter-forecast
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

Download the three CSVs from the competition page into `data/raw/` (see `data/README.md`), then:

```bash
pytest -q                      # 46 tests, no data needed
ruff check .                   # lint
```

Full pipeline, in order:

```bash
# 1. notebooks 01 -> 02 -> 03 -> 04
#    (02 writes data/processed/train_clean.parquet, 03 writes the EDA figures)
python -c "from src.train import fit_and_save_final_models; fit_and_save_final_models()"
python -m src.holdout          # cleaned holdout table for the 290 unseen buildings
python -m src.evaluate         # holdout metrics + error analysis figures
python -m src.explain          # SHAP summaries and plots
streamlit run app/streamlit_app.py
```

The app loads the four saved pipelines from `models/` and the JSON summaries from `reports/`. If a pipeline is missing it falls back to a clearly labelled demo forecast, so the dashboard still renders on a fresh clone.

## Repository map

| Path | Contents |
| --- | --- |
| `data/raw/`, `data/processed/` | CSVs and cleaned parquet (never committed) |
| `models/` | Four saved pipelines, one per meter (committed so the live demo runs the real model) |
| `notebooks/` | 01 problem and data, 02 cleaning, 03 EDA, 04 modelling |
| `src/` | `config`, `data`, `features`, `train`, `holdout`, `evaluate`, `explain`, `report` |
| `app/` | Streamlit dashboard and the forecast service behind it |
| `tests/` | 45 unit and app tests, run in CI |
| `reports/` | Figures, metrics as JSON/CSV, section reports, `final_report.md` |

## Cleaning, in numbers

From `reports/cleaning_log.json`:

- 20,216,100 raw rows to **19,746,594** cleaned rows (97.68%), 19 columns.
- **0** duplicate keys, **0** negative readings.
- **908,409** site-0 electricity readings converted from kBTU to kWh.
- **469,506** electricity rows removed as outages (zero-runs of 24 h or more). The count moves only from 2.48% at a 12-hour threshold to 2.02% at 168 hours, so the rule is not cutting through real behaviour.
- **89,728** statistical outliers flagged and **kept**: the test data contains spikes too.
- Target skewness falls from **104.81** to **-0.28** under `log1p`, which is why the target is modelled on the log scale.

## Course requirements mapping

| Requirement | Where it lives |
| --- | --- |
| 01 Problem definition and data understanding | `notebooks/01_problem_and_data.ipynb`, `reports/report_01_03.md` |
| 02 Data cleaning | `notebooks/02_cleaning.ipynb`, `src/data.py`, `reports/data_report.md` |
| 03 EDA | `notebooks/03_eda.ipynb`, `reports/eda_findings.md` |
| 04 Preprocessing | `src/features.py`, `reports/building_split.json`, `reports/feature_ablation.json` |
| 05 Models | `src/train.py`, `notebooks/04_modeling.ipynb`, `reports/report_04_05.md` |
| 06 Evaluation | `src/holdout.py`, `src/evaluate.py`, `reports/report_06_07.md` |
| 07 Explainable AI | `src/explain.py`, `reports/xai_summary.json` |
| 08 Application and deployment | `app/`, `reports/report_08.md` |

## Team

| Name | Responsibility | Status |
| --- | --- | --- |
| Zeinab Mahrous | 01 Problem and data understanding, 02 Cleaning, 03 EDA | Done |
| Omar Hossam | 04 Preprocessing, 05 Models | Done |
| Sohaila Mohamed | 06 Evaluation, 07 Explainable AI | Done |
| Rania Ahmed | 08 Application and deployment | Done |

## Contributing

- `main` is protected by review: work on a branch and open a pull request.
- Branch names describe the work: `feature/eda`, `fix/units`.
- Commit messages say what changed, not "update".
- Notebook outputs are committed on purpose: GitHub renders them as the evidence behind each
  figure. `nbstripout` is configured (`pre-commit run nbstripout --all-files`) for branches where a
  clean diff matters more than the rendered output.
- `ruff` runs on commit; CI runs it too.
- Code that matters moves out of notebooks into `src/`.
- Seeds are fixed so results reproduce; the building split is frozen in `reports/building_split.json`.
- Raw data is never committed. Trained models are committed, because the public demo needs them.

## Data, licence, citation

The dataset is subject to the Kaggle competition rules and is not redistributed here; see `data/README.md`. Code is MIT (`LICENSE`).

Howard, Balbach, Miller, Haberl, Gowri, Dane. *ASHRAE - Great Energy Predictor III*. Kaggle, 2019.
