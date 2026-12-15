# Sections 1-3: problem, data and exploratory analysis

Draft of Zeinab's part of the final report. Every number here is produced by the notebooks; if a
number changes, the notebook changed first.

## 1. Problem and research question

Buildings account for a large share of energy use, and efficiency investment is priced against a
counterfactual: what the building **would** have consumed without the intervention. That
counterfactual has to come from a model, which makes forecast accuracy a financial question and
not only an engineering one.

Two questions follow. **Q1:** how accurately can hourly consumption be predicted for a building
the model has never seen, per meter type, measured on the log scale (RMSLE)? **Q2:** how much of
the variation in consumption is attributable to outdoor temperature, and does that share differ
between hot and cool sites?

Three hypotheses were stated before the analysis, so the EDA tests them rather than describing
whatever was plotted: cooling dominates the temperature response; seasonality is meter-specific;
generalising to unseen buildings is the binding constraint.

## 2. Data

The ASHRAE Great Energy Predictor III dataset: hourly meter readings for 1,449 buildings at 16 US
sites across the whole of 2016, in four meter types, joined with building metadata and site
weather.

| File | Rows | Grain |
| --- | --- | --- |
| `train.csv` | 20,216,100 | building x meter x hour |
| `building_metadata.csv` | 1,449 | one row per building |
| `weather_train.csv` | 139,773 | one site x hour |

The four meters are not one physical quantity: electricity is kWh (except site 0, which arrives in
kBTU), chilled water is ton-hours, and steam and hot water are kBTU. They are analysed and modelled
separately, and never summed.

## 3. Cleaning

Every rule is parameterised in `src/data.py` and its effect is counted into `cleaning_log.json`,
which `src/report.py` renders into `reports/data_report.md`.

| Step | Rule | Rows affected |
| --- | --- | --- |
| Duplicates | drop repeated (building, meter, timestamp) | 0 |
| Negatives | drop readings below zero | 0 |
| Units | site 0 electricity x 0.2931, kBTU to kWh | 908,409 |
| Electricity outages | drop zero-runs of 24 h or more | 469,506 |
| Other zeros | keep: seasonal, real | 0 |
| Outliers | flag abs(robust z) > 8, keep | 89,728 |
| Weather gaps | fill 6 h or less only | 2.43% of hours remain absent |
| Metadata | no imputation, add missing flags | 53.4% and 75.5% missing |

The cleaned table is **19,746,594** rows, 97.68% of raw, 19 columns. The target is never imputed:
filling it would invent the quantity the model is then scored on.

The outage rule is the one worth defending, so it is tested for sensitivity. The flagged count
moves from 2.48% of raw rows at a 12-hour threshold to 2.02% at 168 hours, which means the rule is
not cutting through real behaviour at 24 hours. 71.4% of the flagged rows come from site 0, which
points at a site-level logging fault rather than individual building behaviour.

One decision came out of the data rather than from the documentation. Weather timestamps are GMT
and meter readings are local, and the shift has to happen **before** the merge, because the merge
joins on `(site_id, timestamp)` and a later shift has already matched the wrong hour. The offset
table is not accepted on documentation: after subtracting it, all sixteen sites peak between 14:00
and 16:00, against a nine-hour spread before, and the three sites with offset zero were already
there. A wrong table would push sites out of the window rather than pull every one into it.

## 4. What the data shows

**The target is heavy-tailed and the log scale is the right one.** Skewness falls from 104.81 to
-0.28 under `log1p`, which matches the RMSLE metric and is why the model trains on the log scale.

**Consumption is concentrated, and unevenly so across meters.** On steam the ten largest building
series carry 93.9% of the meter's total and the top 1% carry 92.0%; on hot water 57.9% and 37.1%;
on chilled water 34.3% and 27.5%; on electricity only 13.5% and 17.2%. Error will therefore be
dominated by a handful of steam series, which is why RMSE and MAE are reported per meter type and
always next to RMSLE, and why electricity can be judged on its own terms while steam cannot.

**Seasonality is meter-specific.** Chilled water runs at 0.29x its own annual average in January
and 1.96x in August; hot water and steam do the mirror image; electricity stays within 0.94x to
1.07x. A single seasonal curve for all four meters would be wrong for at least two of them.

**Cooling responds to heat, electricity barely does.** Chilled water at 26 C or above runs at
**3.10x** its 10-18 C level at hot sites and **3.16x** elsewhere, which confirms H1 for cooling.
Electricity runs at **1.13x** at hot sites against **1.33x** elsewhere, so its response is a
fraction of the cooling response.

These are the numbers after the weather was aligned to local time. Before the shift the same
measurement gave 2.31x for chilled water: a 4-to-7 hour clock error flattens a real physical
relationship into a weak one, without ever producing an error message. That gap is the clearest
evidence in the project that the alignment decision mattered, and it is worth one sentence in the
presentation.

**The daily shape moves with the season.** Hour of day alone does not describe a day: the hourly
profile shifts across months, so hour must be crossed with month or day of year.

**Zeros are behaviour, not faults.** Zero rates run from 4.4% on electricity to 26.9% on hot water,
and they follow the season: hot-water zeros concentrate in summer, chilled-water zeros in winter.
That is why only electricity zero-runs are treated as outages and every other zero is kept.

**Data quality is uneven, and the unevenness is informative.** `floor_count` is missing for 75.5%
of buildings and `year_built` for 53.4%, so both are weak features. Two pairs of sites share a
weather station outright (0 and 8, 7 and 11), and several weather columns do not exist for whole
sites, so they cannot be interpolated and must be declared as missing.

## 5. Three decisions worth defending

1. **Outliers flagged, not dropped.** The test data contains spikes too. Removing them would
   flatter the validation score without making the model better.
2. **Electricity outage zero-runs removed, other zeros kept.** A building does not draw exactly
   zero electricity for a day; it does draw zero chilled water in winter.
3. **Weather shifted per site before the merge.** A 4-to-7 hour misalignment turns temperature
   into noise while validation error still looks plausible, because hour of day and month are also
   in the model. This is the kind of error that costs accuracy without ever looking like a bug.

## 6. Limitations

One year of data, so nothing here speaks to year-to-year variation. No model, so no accuracy claim
yet. The data is American, while the motivation is Egyptian: no conclusion transfers to Egyptian
building stock or tariffs. Weather is a site-level proxy, not building microclimate. Metadata is
too incomplete for conclusions that depend on floor count or year built. The outlier flag and the
outage rule are both judgement calls with stated sensitivity. And the temperature response is
descriptive: it is confounded by season, occupancy and building type, and a causal claim would need
a design this project does not attempt.

## 7. Hand-off to modelling

`03_eda.ipynb` section 14 is the contract for the next stage: one model per meter type, `log1p`
target with `expm1` inverse, group split by `building_id`, no `building_id` as a feature, weather
aligned and lagged, and `rel` excluded from predictors because it is computed from the full series
and therefore leaks the future.
