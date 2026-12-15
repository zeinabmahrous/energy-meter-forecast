# Data

The raw data is not stored in this repository: it is large, and the competition rules forbid
redistribution.

## Where to get it

1. Open the competition page: <https://www.kaggle.com/c/ashrae-energy-prediction/data>
2. Accept the competition rules with your Kaggle account.
3. Download and unzip into `data/raw/` so that the folder contains exactly:

```
data/raw/
├── train.csv
├── building_metadata.csv
└── weather_train.csv
```

`test.csv` and `weather_test.csv` are not needed until a submission is built.

## What each file holds

| File | Grain | Notes |
| --- | --- | --- |
| `train.csv` | one building x meter x hour | the target is `meter_reading` |
| `building_metadata.csv` | one row per building | site, primary use, floor area, year built |
| `weather_train.csv` | one site x hour | air temperature and six other columns |

## Two things that catch people out

- **Site 0 electricity is in kBTU**, not kWh. Every other electricity reading is kWh.
  `src/data.py` converts it with the documented factor 0.2931, and only for site 0.
- **Weather timestamps are GMT** while meter readings are local time. `clean_weather` shifts
  each site by its documented UTC offset before the merge; the shift is verified against the
  temperature peak in `notebooks/02_cleaning.ipynb`, section 9.

## Output

`notebooks/02_cleaning.ipynb` writes `data/processed/train_clean.parquet`. That file is what
everything downstream reads, and it is never committed.
