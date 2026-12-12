# Data

The dataset is **not** stored in this repository. It is too large for git, and it is subject to the Kaggle competition rules, which forbid redistribution.

## Get it

1. Accept the competition rules on the Kaggle page first. The download fails without it.
2. Download from https://www.kaggle.com/c/ashrae-energy-prediction

```bash
kaggle competitions download -c ashrae-energy-prediction -p data/raw
cd data/raw && unzip '*.zip' && cd ../..
```

## Files needed

Put them in `data/raw/`. Every notebook and module reads from there, so nobody needs to change a path.

- `train.csv`
- `building_metadata.csv`
- `weather_train.csv`

## Meter types

| `meter` | Meaning |
| --- | --- |
| 0 | Electricity |
| 1 | Chilled water |
| 2 | Steam |
| 3 | Hot water |

Not every building has every meter type.

## Known issues

- Readings are in **kBTU**. Electricity must be converted to kWh (multiply by 0.2931) before training or reporting.
- There are gaps in the readings, and some buildings cover only part of the period.
- `test.csv` has no target column, so scoring happens on a validation split of `train.csv`.
