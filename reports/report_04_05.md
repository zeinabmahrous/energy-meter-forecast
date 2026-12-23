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
