# Energy Meter Forecast (ASHRAE)

Forecasting building energy consumption from hourly smart-meter data, and explaining what drives it.

## Problem

Buildings take a large share of a country's electricity, and it is peak demand that forces expensive supply-side fixes. The ASHRAE competition frames the same problem as **counterfactual estimation**: estimate what a building *would* have consumed without the efficiency measures it received. That is exactly what pay-for-performance contracts need in order to price the savings.

## Research question

How accurately can we forecast building energy consumption while generalising to buildings the model has never seen, and how much of the variation is temperature-driven cooling demand?

## Dataset

[ASHRAE Great Energy Predictor III](https://www.kaggle.com/c/ashrae-energy-prediction): hourly meter readings from over 1,000 buildings across three years, in four meter types (electricity, chilled water, steam, hot water), joined with building metadata and local weather.

The data is **not** stored in this repository. It is large and it is subject to the competition rules, which forbid redistribution. See `data/README.md`.

## Metrics

- **RMSLE**, the competition metric.
- **RMSE** and **MAE** in kWh after unit conversion.

## Units

Meter readings are in kBTU. Electricity is converted to kWh (multiply by 0.2931) before training and before reporting any number.

## Validation

- Group split by `building_id`, so the score reflects generalisation to unseen buildings.
- Any time-based evaluation is chronological, never random.
- Random splits are forbidden here: they leak future readings into training.

## Evaluation note

`test.csv` has no target, so every score reported in this repository comes from a validation split of `train.csv`. Those numbers are **not** comparable with the Kaggle leaderboard.

## Course requirements mapping

| Requirement | Where it lives | Status |
| --- | --- | --- |
| 01 Problem definition and data understanding | `notebooks/01_problem_and_data.ipynb` | Planned |
| 02 Data cleaning | `notebooks/02_cleaning.ipynb` | Planned |
| 03 EDA | `notebooks/03_eda.ipynb`, `reports/figures/` | Planned |
| 04 Preprocessing | `src/features.py` | Planned |
| 05 Models | `src/train.py` | Planned |
| 06 Evaluation | `src/evaluate.py` | Planned |
| 07 Explainable AI | `src/explain.py` | Planned |
| 08 Application and deployment | `app/streamlit_app.py` | Planned |
| Anomaly detection | `src/anomaly.py` | Planned |

## Repository layout

| Path | Contents |
| --- | --- |
| `data/raw/` | Downloaded CSVs (not tracked) |
| `data/processed/` | Cleaned parquet (not tracked) |
| `notebooks/` | Problem definition, cleaning, EDA, modelling |
| `src/` | Reusable code: data loading, features, training, evaluation, explanations, anomalies |
| `app/` | Streamlit application |
| `tests/` | Tests |
| `reports/` | Figures and the final report |

## Results

To be filled once the baseline is trained.

## How to run

```bash
git clone <repo-url>
cd energy-meter-forecast
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the data (see `data/README.md`), then run the notebooks in order.

## Contributing

- Nobody pushes to `main`. Every change goes through a branch and a pull request, reviewed by a teammate.
- Branch names describe the work: `feature/eda`, `feature/lgbm-model`, `fix/units`.
- Commit messages say what changed: `Add lag features for hourly consumption`, not `update`.
- Notebook outputs are stripped before committing (`nbstripout`).
- Code that matters moves out of notebooks into `src/`.
- Random seeds are fixed so results reproduce.
- Data and trained models are never committed.

## License

MIT. See `LICENSE`.

## Citation

Howard, Balbach, Miller, Haberl, Gowri, Dane. *ASHRAE - Great Energy Predictor III*. Kaggle, 2019.

## Team

| Name | Responsibility | Status |
| --- | --- | --- |
| Zeinab Mahrous | 01 Problem and data understanding, 02 Cleaning, 03 EDA | In progress |
| Omar Hossam | 04 Preprocessing, 05 Models | Planned |
| Sohaila Mohamed | 06 Evaluation, 07 Explainable AI | Planned |
| Rania Ahmed | 08 Application and deployment | Planned |
