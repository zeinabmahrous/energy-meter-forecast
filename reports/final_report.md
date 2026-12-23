# Energy Meter Forecast (ASHRAE) — Final Project Report

Combined end-to-end report covering Steps 01–08: Problem Definition & Data Understanding, Data Cleaning, Exploratory Data Analysis, Feature Engineering & Preprocessing, Model Development & Tuning, Holdout Evaluation & Reliability, Explainable AI (SHAP), and Streamlit Application & Deployment.

---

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

---

# Sections 4–5: Preprocessing and Modelling

Draft of Omar's part of the final report. Every number below comes directly from `reports/building_split.json`, `reports/feature_ablation.json`, `reports/modeling_baseline_comparison.json`, `reports/tuning_results.json`, and `reports/model_manifest.json`.

---

## 1. Validation Split (Unseen Buildings)

The goal is to predict hourly energy use (`meter_reading`) for **buildings the model has never seen**, training **one separate model per meter** (because the four meters use different physical units and behave differently across seasons).

- **Outer split (80 / 20 by `building_id`, stratified by `site_id`, seed `42`):**
  - **1,159 development buildings** — used for all feature checks, 5-fold cross-validation, and tuning.
  - **290 holdout test buildings** — saved in `reports/building_split.json` and kept untouched for Step 06 final evaluation.
- **Inner split:** 5-fold `GroupKFold` grouped by `building_id` inside the development buildings. No building ever appears in both training and validation.

| Meter | Dev buildings | Holdout buildings | Dev rows |
| --- | ---: | ---: | ---: |
| electricity (0) | 1,130 | 283 | 9,263,025 |
| chilledwater (1) | 390 | 108 | 3,281,017 |
| steam (2) | 258 | 66 | 2,160,307 |
| hotwater (3) | 114 | 31 | 991,840 |

---

## 2. Feature Engineering and Preprocessing (`src/features.py`)

### Feature changes
- **Time:** extracted `hour`, `dayofweek`, `is_weekend`, `month`, `dayofyear`, plus cyclical `hour_sin`/`hour_cos` and `doy_sin`/`doy_cos`.
- **Building:** replaced raw `square_feet` with `log1p(square_feet)` (`log_square_feet`) to fix heavy floor-area skew. Kept `year_built`, `floor_count`, and their missing flags after testing them in ablation (below).
- **Weather:** added `cdh` (`max(air_temperature - 18, 0)`), `hdh` (`max(18 - air_temperature, 0)`), and `temp_dew_diff` (`air_temperature - dew_temperature`, a humidity proxy). Dropped `wind_direction` because it had almost no predictive signal.
- **Prevented leakage:** excluded `meter_reading` (target), `building_id` (used only for grouping), `timestamp`, `meter` (constant per meter model), and `outlier_z` / `is_outlier` (computed from the target).

### Feature check (5-fold `GroupKFold` Ridge RMSLE, lower is better)

| Meter | Raw features | Dropped `year_built` & `floor_count` | **Final engineered features** | Delta vs Raw |
| --- | ---: | ---: | ---: | ---: |
| electricity | `1.0931` | `0.9569` | **`0.9497`** | **`-0.1435`** |
| chilledwater | `1.9551` | `1.9038` | **`1.9131`** | **`-0.0420`** |
| steam | `2.3548` | `2.3201` | **`2.3129`** | **`-0.0420`** |
| hotwater | `2.2439` | `2.2568` *(worse)* | **`2.1915`** | **`-0.0524`** |

Engineered features improved Ridge RMSLE across all four meters (`-0.042` to `-0.144`), and keeping `year_built` and `floor_count` (with missingness flags) improved three of four meters (most notably `hotwater` and `electricity`).

### Fold-safe preprocessing (`make_sklearn_preprocessor`)
All learned steps run inside a scikit-learn `Pipeline` fitted on each training fold only (never on validation data):
- **Numeric columns:** fill missing values with the training-fold median (`SimpleImputer`), then standardize with `StandardScaler` for Ridge (not needed for Random Forest).
- **Categorical columns (`primary_use`, `site_id`):** fill missing with most frequent value, then `OneHotEncoder(handle_unknown="ignore", min_frequency=10)` so rare categories are grouped safely and unseen categories never crash the app.
- **Target skew:** this is regression (not classification, so class balancing does not apply). We train on `log1p(meter_reading)` and invert predictions with `expm1` clipped at `0`.

---

## 3. Models Tested and Default Results (`src/train.py`)

We tested three approaches on the exact same 5-fold `GroupKFold` splits:
1. **Group-Mean Baseline (`primary_use × hour`):** simple average lookup with no ML.
2. **Ridge Regression:** linear regression with L2 penalty (`alpha`) so correlated weather features stay stable.
3. **Random Forest Regressor:** averages 100–150 decision trees to capture nonlinear patterns (e.g., cooling jumping above 20°C). Uses `max_samples=100,000` per tree to stay fast on millions of rows.

*(Logistic Regression was excluded because the target is continuous; KNN was excluded because distance search does not scale to 20M rows.)*

### Default 5-fold CV comparison (`log1p` target)

| Meter | Baseline RMSLE | Ridge RMSLE *(fit)* | Random Forest RMSLE *(fit)* | Best MAE | Best R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| electricity | `1.4534` | `0.9498` *(87.0s)* | **`0.9445`** *(43.5s)* | `97.3` (Ridge) / `98.4` (RF) | `0.352` (RF) |
| chilledwater | `2.4965` | `1.9132` *(15.4s)* | **`1.8325`** *(16.6s)* | `373.6` (RF) | `0.231` (RF) |
| steam | `2.7148` | **`2.3132`** *(9.5s)* | `2.3308` *(12.3s)* | `16,867` (RF) | `0.146` (Ridge) |
| hotwater | `2.6708` | `2.1906` *(4.3s)* | **`2.1841`** *(7.6s)* | `379.9` (RF) | `-0.154` (RF) |

### Controlled experiments (5-fold CV RMSLE)

| Meter | Ridge `log1p` vs native | RF `log1p` vs native | RF keep outliers vs drop train outliers |
| --- | --- | --- | --- |
| electricity | **`0.9498`** vs `1.5710` | **`0.9445`** vs `1.1965` | `0.9445` vs `0.9443` |
| chilledwater | **`1.9132`** vs `2.8503` | **`1.8325`** vs `2.3435` | `1.8325` vs `1.8267` |
| steam | **`2.3132`** vs `5.2040` | **`2.3308`** vs `3.1010` | `2.3308` vs `2.3329` |
| hotwater | **`2.1906`** vs `3.5860` | **`2.1841`** vs `2.7805` | `2.1841` vs `2.1952` |

- **`log1p` target wins decisively** on RMSLE and MAE across every meter and both models.
- **Keeping outliers is confirmed:** dropping `is_outlier` rows from training folds barely changed validation error.

---

## 4. Hyperparameter Tuning and Final Selection

We tuned Ridge (`alpha` from `0.1` to `10,000`) and Random Forest (`max_depth`, `min_samples_leaf`, `max_features`, `n_estimators`) on development buildings only.

| Meter | Ridge default → tuned | RF default → tuned | Selected final model | Final CV RMSLE | Final MAE | Final R² | Saved size |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| **electricity** | `0.9498` → `0.9492` | `0.9445` → **`0.9288`** | Tuned RF (`depth=12, leaf=50, feat=0.35, trees=150`) | **`0.9288`** | `93.65 kWh` | `0.424` | `3.71 MB` |
| **chilledwater** | `1.9132` → `1.9080` | **`1.8325`** vs `1.8330` | Default RF (`depth=16, leaf=20, feat=sqrt, trees=100`) | **`1.8325`** | `373.6 ton-hr` | `0.231` | `11.12 MB` |
| **steam** | `2.3132` → **`2.2916`** | `2.3308` → `2.2938` | Tuned Ridge (`alpha=10,000`, 43 weights) | **`2.2916`** | `16,886 kBTU` | `0.149` | `3.3 KB` |
| **hotwater** | `2.1906` → `2.1773` | `2.1841` → **`2.1470`** | Tuned RF (`depth=10, leaf=50, feat=sqrt, trees=100`) | **`2.1470`** | `385.1 kBTU` | `-0.245` | `2.23 MB` |

**Why these choices make sense:**
- Stronger regularization (`alpha=10,000` for Ridge; shallower depth and `min_samples_leaf=50` for RF) stopped models from memorizing training buildings and improved unseen-building scores on `electricity`, `steam`, and `hotwater`.
- On `chilledwater`, default RF slightly beat every tuned setting, so we kept default RF.
- On `steam`, Tuned Ridge slightly beat Tuned RF while using only 43 weights.

A quick Fold-0 Actual-vs-Predicted sanity check is saved at `reports/figures/modeling_actual_vs_pred.png`.

---

## 5. Limitations and Hand-off (Steps 06–08)

- **Limitations:** Only one year of data (2016) from 16 US sites. Thermal meters (`chilledwater`, `steam`, `hotwater`) have high zero rates and wide building-to-building spread, making unseen buildings much harder to predict than electricity.
- **Hand-off artifacts:**
  - **4 self-contained pipelines** (preprocessing + `log1p`/`expm1` + model): `models/model_meter_{0..3}_*.joblib` (rebuilt via `src.train.fit_and_save_final_models()`).
  - **Input schema, allowed categories, and CV metrics:** `reports/model_manifest.json`.
  - **Untouched 290 holdout buildings for Step 06:** `reports/building_split.json`.

---

# Sections 6–7: Model Evaluation and Explainable AI

Draft of Sohaila's part of the final report. Every number below comes directly from `reports/evaluation_results.json`, `reports/evaluation_summary.csv`, `reports/evaluation_worst_buildings.csv`, `reports/xai_importance.csv` and the console output of `python -m src.evaluate` / `python -m src.explain`.

---

## 6. Model Evaluation, Error Analysis and Reliability

### 6.1 Evaluation setup

- **Test data:** the 290 holdout buildings (4,050,405 hourly rows) defined in `reports/building_split.json`. The models never saw these buildings during training, cross-validation or tuning, so the scores measure how the models behave on **new buildings**.
- **Same cleaning as the training data:** the holdout table was built with the project's own functions from `src/data.py` (unit conversion, outage removal, outlier flagging, local-time weather merge), using the same parameters as `notebooks/02_cleaning.ipynb`.
- **One model per meter**, as selected in Step 05. Each model predicts `log1p(meter_reading)`; predictions are converted back to the original unit before scoring.
- **Task type:** regression, so we report RMSLE, MAE, RMSE and R². Classification metrics (accuracy, ROC-AUC) do not apply.

| Meter | Unit | Holdout rows | Holdout buildings |
| --- | --- | ---: | ---: |
| electricity | kWh | 2,328,379 | 283 |
| chilledwater | ton-hours | 901,423 | 108 |
| steam | kBTU | 548,406 | 66 |
| hotwater | kBTU | 272,197 | 31 |

MAE and RMSE are in the unit of each meter, so they must **not** be compared across meters.

### 6.2 Metrics

- **RMSLE** (the competition metric, lower is better): error measured on the log scale, so a 2x mistake counts the same for a small and a large building.
- **MAE:** the average absolute error in the meter's unit.
- **RMSE:** like MAE but squares the errors first, so a few very large errors dominate it.
- **R²:** how much better the model is than always predicting the average (1 = perfect, 0 = no better than the average, negative = worse).
- **Within x2:** share of predictions whose log error is at most `ln 2`, i.e. the prediction is roughly within a factor of 2 of the real reading.

| Meter | Model | RMSLE (holdout) | RMSLE (CV) | MAE | RMSE | R² (holdout) | R² (CV) | Within x2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| electricity | tuned RF | **0.893** | 0.929 | 90.3 | 275.5 | 0.394 | 0.424 | 63.2% |
| chilledwater | default RF | 1.946 | 1.833 | 872.4 | 16,415.1 | -0.001 | 0.231 | 34.0% |
| steam | tuned Ridge | 2.010 | 2.292 | 985.6 | 2,693.3 | 0.159 | 0.149 | 32.8% |
| hotwater | tuned RF | 2.173 | 2.147 | 234.9 | 496.5 | 0.083 | -0.245 | 13.1% |

The "CV" columns are the 5-fold group cross-validation scores on the development buildings from Step 05.

**What the table shows**

1. **Holdout scores are close to the cross-validation scores** for every meter (for example electricity 0.893 vs 0.929). The models did not simply memorise the training buildings, and the validation setup did not leak information.
2. **Electricity is the only meter with reasonable accuracy:** 63% of its predictions are within a factor of 2 and R² is 0.39. The other three meters are much weaker (13% to 34% within a factor of 2).
3. **Chilled water has R² of about 0 and an extreme RMSE (16,415 against an MAE of 872).** The RMSE is roughly 19 times the MAE, which means a few very large errors on the biggest buildings dominate the squared error. In raw units the chilled-water model is no better than predicting the average, even though its RMSLE (1.95) shows it still captures part of the pattern on the log scale. RMSLE is therefore the fairer headline metric, as stated in the project README.
4. **Steam looks better on the holdout (RMSLE 2.01) than in cross-validation (2.29).** Its cross-validation RMSE was 212,948 against 2,693 on the holdout, which suggests the development folds contained extreme buildings that the holdout happens to lack. This should be read as luck in the split, not as the model improving.
5. **Hot water is the weakest meter** (RMSLE 2.17, 13% within a factor of 2) and is evaluated on only 31 buildings, so its score is also the least stable (its CV standard deviation was 0.23).
6. The **macro-building RMSLE** (average of per-building scores, so each building counts equally) is lower than the pooled RMSLE for electricity (0.767 vs 0.893), meaning some difficult buildings pull the pooled error up. For the other meters it is 1.704 (chilled water), 1.792 (steam) and 2.080 (hot water).

Figures per meter: `reports/figures/eval_<meter>_actual_vs_pred.png` (predicted against real on a log scale; points on the red diagonal are perfect), `eval_<meter>_residuals.png` (errors against the prediction, and their distribution) and `eval_<meter>_worst_buildings.png`.

### 6.3 Error analysis

**Where the models fail by building type (RMSLE by `primary_use`, groups with at least 1,000 rows).**

| Meter | Hardest building types | Easiest building types |
| --- | --- | --- |
| electricity | Utility 1.97, Manufacturing/industrial 1.63, Technology/science 1.34 | Warehouse/storage 0.43, Healthcare 0.52, Parking 0.61 |
| chilledwater | Utility 3.64, Manufacturing/industrial 2.57, Public services 2.30 | Lodging/residential 1.27, Healthcare 1.35, Food sales and service 1.60 |
| steam | Entertainment 2.09, Lodging/residential 2.08, Education 2.08 | Parking 0.49, Public services 1.15, Utility 1.18 |
| hotwater | Technology/science 2.50, Office 2.32, Entertainment 2.28 | Lodging/residential 1.97, Education 2.11, Public services 2.16 |

Utility and industrial buildings are the hardest for electricity and chilled water. Their consumption depends on process loads that the available features (size, weather, time of day) do not describe.

**Where the models fail by time of year (RMSLE by month).**

- Electricity is stable through the year (0.83 to 0.99, worst in July).
- Chilled water is also fairly flat (1.77 in June to 2.08 in April).
- **Steam is worst in summer** (June 2.39, July 2.40, August 2.27) and best in December (1.48). Steam use is low in summer, when many readings are zero or tiny, and relative (log) errors are large on small values.
- **Hot water is worst from April to October** (2.23 to 2.40) and best in January (1.78), for the same reason.

**The worst individual buildings (RMSLE per building).**

| Meter | Three worst buildings (RMSLE) |
| --- | --- |
| electricity | 112 (3.00), 854 (2.74), 285 (2.63) |
| chilledwater | 954 (4.87), 1130 (4.42), 778 (4.39) |
| steam | 750 (4.60), 954 (4.12), 772 (3.77) |
| hotwater | 998 (3.34), 217 (3.08), 1293 (2.96) |

The same buildings appear in several meters' worst-ten lists: building 799 (electricity, chilled water and steam), 954 (chilled water and steam), 285 (electricity and chilled water), 791 (chilled water and steam) and 1235 (chilled water and hot water). This points to **building-specific behaviour that the model cannot see** (operating schedule, equipment, how the building is used), rather than random noise. A natural improvement would be extra building descriptors, or a short history of each building's readings, which is not available for brand-new buildings.

**Bias.** The average log residual (actual minus predicted) is positive for every meter: +0.09 (electricity), +0.12 (chilled water), +0.08 (steam) and +0.19 (hot water). The models slightly **under-predict** on average, most clearly for hot water.

### 6.4 Reliability and uncertainty

- The models output a **single estimate in the meter's unit, not a probability**. There is no classification score to calibrate, so no calibration claim is made.
- To give users an idea of how much to trust an estimate, we measured the spread of the holdout errors. The table shows the 10th and 90th percentile of the log residual, and what they mean as multipliers of the prediction (approximate, for readings well above zero):

| Meter | Residual 10th percentile | Residual 90th percentile | Real reading is typically between |
| --- | ---: | ---: | --- |
| electricity | -0.85 | +1.09 | 0.43x and 3.0x the prediction |
| chilledwater | -2.55 | +2.07 | 0.08x and 7.9x |
| steam | -3.03 | +2.01 | 0.05x and 7.5x |
| hotwater | -3.04 | +2.66 | 0.05x and 14.3x |

  For example, for electricity about 80% of holdout readings fell within this band. For chilled water, steam and hot water the band is so wide that an individual estimate is only a rough order of magnitude.
- **Limits of these intervals:** they are computed over all holdout rows together, so they describe typical behaviour and are not guaranteed for one particular building (error clearly differs by building type and by month, see 6.3). They are an honest indication of uncertainty, not a calibrated prediction interval. The values are stored in `reports/evaluation_results.json` (`residual_q10_q90_log`) so the Streamlit application can show a range next to each estimate.
- **Recommendation:** electricity estimates can be shown as a useful forecast with a range. Chilled water, steam and hot water estimates should be labelled as low-confidence.

---

## 7. Explainable AI (SHAP)

### 7.1 Method

- **SHAP** was chosen because it works for both model types in this project: `TreeExplainer` for the Random Forests (electricity, chilled water, hot water) and `LinearExplainer` for the Ridge model (steam).
- Explanations are computed on a **random sample of 1,500 holdout rows per meter** (SHAP on millions of rows is too slow), on the log scale the models predict. A SHAP value says how much a feature pushed one prediction up (+) or down (-); `exp(value)` is the multiplicative effect (about +0.69 means roughly doubling).
- The one-hot columns of `primary_use` and `site_id` are merged back into a single feature, so importance is reported per original feature.
- Figures: `xai_<meter>_global_bar.png`, `xai_<meter>_beeswarm.png`, `xai_<meter>_dependence.png`, `xai_<meter>_local_*.png` in `reports/figures/`.

### 7.2 Global behaviour: what drives the predictions

Share of total mean absolute SHAP value (top five features per meter):

| Rank | electricity | chilledwater | steam | hotwater |
| --- | --- | --- | --- | --- |
| 1 | `log_square_feet` 61.6% | `site_id` 19.4% | `site_id` 19.6% | `site_id` 20.8% |
| 2 | `primary_use` 9.6% | `log_square_feet` 18.9% | `log_square_feet` 17.7% | `log_square_feet` 17.4% |
| 3 | `site_id` 8.5% | `air_temperature` 11.2% | `hdh` 7.8% | `hdh` 10.1% |
| 4 | `floor_count` 5.3% | `hdh` 9.3% | `dew_temperature` 6.1% | `air_temperature` 7.2% |
| 5 | `floor_count_missing` 3.7% | `cdh` 8.2% | `air_temperature` 5.4% | `cdh` 6.0% |

**In plain language**

- **Electricity is mostly a matter of building size** (about 62% from floor area alone), followed by the building type and the site. Weather matters very little (`cdh` 0.8%, `air_temperature` 0.7%). This agrees with the EDA, where electricity responded only weakly to heat (about 1.13x to 1.33x) compared with chilled water (about 3.1x).
- **Chilled water, steam and hot water depend on the site, the size and the weather.** Cooling and heating degree hours (`cdh`, `hdh`) and air temperature are all among the top five. This matches the physics: the heating meters (steam, hot water) respond to `hdh`, and the cooling meter to temperature and `cdh`.

### 7.3 Do the explanations agree with domain knowledge?

**Electricity beeswarm (`xai_electricity_beeswarm.png`).** Each dot is one prediction; position shows how much the feature pushed it up or down, colour shows the feature value.

- `log_square_feet`: large buildings (red) push the prediction up by as much as about +2 (roughly 7x), small buildings (blue) push it down by about -2.5. Bigger buildings use more electricity, as expected.
- `floor_count`: taller buildings push the prediction up, low-floor buildings push it down.
- `primary_use`: Parking pushes the prediction down strongly (about -1.3 to -1.0), which is sensible because parking structures need little power. Education pushes slightly up.
- `site_id`: buildings at site 5 are pushed down (about -1.0 to -0.3) and at site 7 pushed up (about +1.0 to +1.2). These are location offsets that the building features do not explain (see 7.5).

**Dependence plots (`xai_<meter>_dependence.png`).** They show how the prediction changes with one feature at a time.

- **Chilled water vs air temperature:** the effect rises in an S-shape. Below about 5 C it pushes the prediction down by about 0.5 to 0.8, it crosses zero near 14 to 15 C, and above about 25 C it levels off at about +0.4 (roughly 1.5x). More cooling is used when it is hot, and the effect saturates when the cooling plant is already working near its capacity. This is the expected physical behaviour, and it matches the EDA finding that chilled water runs at about 3.1x its mild-weather level above 26 C (the full effect is shared with the correlated features `cdh` and `dew_temperature`).
- **Electricity vs air temperature:** the effect is tiny (at most about +0.06, i.e. about 6%) and shows a mild rise above about 22 C, which is consistent with a small cooling load and with the weak temperature response seen in the EDA.
- **Hour of day:** for both meters the night hours (0 to 6) push the prediction down and the working hours (about 8 to 23) push it up, as expected for buildings that operate during the day. The effect is small for chilled water (about -0.3 to +0.1) and for electricity (about -0.05 to +0.05) compared with the effect of size or site.

### 7.4 Local behaviour: why individual predictions were made

For each meter, three predictions from the 1,500-row holdout sample were explained (`xai_<meter>_local_*.png`): the **highest** prediction, a **typical** one (its prediction is closest to the median prediction; this does not mean it is accurate) and the **worst miss** (largest log error in the sample). "x" is the multiplicative effect of the feature on the prediction.

| Meter | Case | Building | Predicted | Actual | Main drivers |
| --- | --- | ---: | ---: | ---: | --- |
| electricity | highest | 799 | 1,892 | 10,227 | floor area x7.0, site 7 x3.1, 26 floors x1.3, Education x1.2 |
| electricity | typical | 1146 | 70 | 81 | all effects small (x0.9 to x1.2) |
| electricity | worst miss | 1285 | 223 | 0 | floor area x2.2, Healthcare x1.3, site 14 x1.2 |
| chilledwater | highest | 29 | 4,098 | 9,286 | site 0 x2.7, built 2006 x2.0, air temperature 30 C x1.6, dew point 23 C x1.5, `cdh` x1.5 |
| chilledwater | typical | 184 | 69 | 0.2 | air temperature 42 C x1.5, `cdh` x1.4, small floor area x0.5 |
| chilledwater | worst miss | 778 | 16 | 496,082 | site 6 x0.4, `cdh` = 0 x0.7, floor area x0.7 |
| steam | highest | 1200 | 36,563 | 13,777 | floor area x4.9, `hdh` 43.6 x3.6, dew point -29 C x2.2, air temperature -26 C x2.1 |
| steam | typical | 978 | 138 | 448 | floor area x2.3, site 9 x0.4 |
| steam | worst miss | 1200 | 933 | 0 | floor area x4.9, site 13 x1.8; warm weather only x0.8 |
| hotwater | highest | 1321 | 1,041 | 2,111 | floor area x2.3, `hdh` 25.8 x1.9, air temperature -8 C x1.7, site 14 x1.5 |
| hotwater | typical | 1293 | 25 | 0 | site 14 x2.0, floor area x0.8 |
| hotwater | worst miss | 1321 | 819 | 0 | floor area x2.4, `hdh` 15.8 x1.7, air temperature 2 C x1.5 |

**What these examples show**

1. **Size and site decide the level, weather decides the adjustment.** Building 799 (electricity) is predicted high because it has a very large floor area and sits at site 7. Even so the model under-predicts it by about 5x, and the same building also appears among the worst buildings for chilled water and steam (section 6.3).
2. **Weather acts in the physically sensible direction.** For the hot chilled-water case the high temperature, dew point and `cdh` all push the prediction up. For the steam and hot-water cases, cold air temperature and high `hdh` push the prediction up.
3. **Most of the worst misses are readings of exactly zero.** In three of four meters the largest error in the sample is a real reading of 0 that the model predicted as 223 kWh, 933 kBTU and 819 kBTU. A model that only sees size, weather and time cannot know that a meter or heating system is switched off, or that a zero is a data gap. The zero rates found in the EDA (4.4% for electricity up to 26.9% for hot water) make this a recurring source of error.
4. **Chilled-water building 778 is an extreme example:** the recorded reading (496,082) is about 32,000 times the prediction (16). Such readings are probably sensor or data artefacts. They were flagged but kept (a project decision in Step 02), and cases like this are consistent with the very large RMSE of chilled water in section 6.2.
5. **The Ridge model for steam adds effects up linearly.** At -26 C the cold-weather terms keep adding to the prediction (building 1200 is over-predicted by about 2.7x), and it cannot learn that a building's steam use is zero in warm weather, because size always pushes the prediction up.

### 7.5 Limitations and bias of the explanations

- **`site_id` is the top feature for three meters.** With only 16 sites, the model partly learns "which site is this" (local climate, shared weather stations, site-specific data quirks) instead of a physical rule. For example, buildings at site 5 are pushed down and at site 7 pushed up for electricity, regardless of size. This may not transfer to a new site. Unknown sites in the application are ignored by the encoder (`handle_unknown="ignore"`), so predictions for them will be less reliable.
- **`floor_count_missing` (3.7% for electricity) is not a physical driver.** It is a data-collection flag that probably stands in for which sites or sources report floor counts, which shows the model also uses data-quality patterns.
- **Correlated weather features share the credit.** `air_temperature`, `dew_temperature`, `cdh` and `hdh` carry overlapping information, so SHAP splits the importance between them. No single one of them should be read as "the" cause. For the Ridge model, the linear explainer also treats features as independent.
- **SHAP explains the model, not the real building.** It shows what the model relies on, which is only as good as the model itself. Given the low accuracy for chilled water, steam and hot water (section 6), these explanations should be read as "what the model uses", not as proven causes of energy use.
- **Sampling:** the importances come from 1,500 rows per meter and are approximate. The ranking of the first few features is reliable, but small differences (for example 7.2% vs 6.0%) are not.

---

# Step 08 – Streamlit Application & Deployment

## Objective

Develop an interactive Streamlit dashboard to present the energy meter forecasting results and allow users to explore 24-hour energy consumption forecasts.

## Implemented Features

- Built a Streamlit application for energy meter forecasting (`app/streamlit_app.py`).
- Added user inputs for selecting meter type, site, building use, and forecast settings.
- Integrated the forecasting service (`app/forecast_service.py`) with the application.
- Added support for loading trained model pipelines from the `models/` directory.
- Implemented a clearly labeled demo fallback when trained models are unavailable.
- Integrated evaluation results, 80% uncertainty bands, SHAP feature importance, and project reports from the `reports/` directory.
- Added forecast visualization, counterfactual CSV replay, and reporting sections.

## Integration with Other Steps

- **Step 04:** Uses the feature engineering pipeline to prepare forecast input data.
- **Step 05:** Loads trained forecasting models (`models/model_meter_{0..3}_*.joblib`) and `reports/model_manifest.json`.
- **Step 06:** Loads holdout evaluation metrics and uncertainty intervals from `reports/evaluation_results.json`.
- **Step 07:** Displays SHAP feature importance from `reports/xai_summary.json` and figures in `reports/figures/`.

## How to Run

From the repository root:

```bash
streamlit run app/streamlit_app.py
```

## Status

The Streamlit application has been implemented and tested locally.
