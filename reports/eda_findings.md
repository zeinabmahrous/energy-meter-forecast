# EDA findings

1. **Electricity concentration.** The 10 largest building series account for 13.5% of this meter's total readings; the top 1% account for 17.2%. Evaluate error by meter and by building, not only globally.
2. **Chilledwater concentration.** The 10 largest building series account for 34.3% of this meter's total readings; the top 1% account for 27.5%. Evaluate error by meter and by building, not only globally.
3. **Steam concentration.** The 10 largest building series account for 93.9% of this meter's total readings; the top 1% account for 92.0%. Evaluate error by meter and by building, not only globally.
4. **Hotwater concentration.** The 10 largest building series account for 57.9% of this meter's total readings; the top 1% account for 37.1%. Evaluate error by meter and by building, not only globally.
5. **Chilledwater seasonality.** It shows a strong seasonal range: 1.96x its own average in Aug and 0.29x in Jan.
6. **Hotwater seasonality.** It shows a strong seasonal range: 2.28x its own average in Jan and 0.37x in Jul.
7. **Steam seasonality.** It shows a strong seasonal range: 1.97x its own average in Jan and 0.47x in Jul.
8. **Electricity monthly profile.** Relative consumption ranges from 0.94x to 1.07x its series average (peak Sep, low May).
9. **Electricity calendar pattern.** Weekend average is 84% of weekday average after normalizing each building-meter series by its own mean.
10. **Temperature association.** Warm (>=26 C) to mild (10-18 C) relative consumption ratios: electricity: 1.13x (hot sites), 1.33x (other sites); chilledwater: 3.10x (hot sites), 3.16x (other sites). These are observational associations, not causal effects.
11. **Building-use heterogeneity.** Median electricity intensity is highest for Utility (98.45 native units/sq ft/year) and lowest for Parking (1.31). Interpret only categories with adequate building counts.
12. **Weather clock check.** 16 of 16 sites have a post-shift mean-temperature peak between 14:00 and 16:00. The raw GMT and shifted local diagnostics are shown separately; do not infer the timezone from electricity-load peak alone.
13. **Potential shared weather stations.** Temperature series are >99% identical for site pairs: 0 and 8, 7 and 11. Investigate before interpreting site-level weather differences.
14. **Structural weather missingness.** Near-complete missingness detected (precip_depth_1_hr: sites [1, 5, 12]; sea_level_pressure: sites [5]; cloud_coverage: sites [7, 11]); interpolation cannot recover a sensor variable that was never recorded.
15. **Residual electricity zeros.** 60,663 rows (0.52%) remain after the long-zero-run filter. Inspect their duration and building distribution before changing the rule.
16. **Interpretation guardrail.** Relative consumption removes scale differences within each building-meter series, but row-weighted averages still give more influence to series with longer coverage.

Figures: 01_target_distribution.png, 02_seasonality.png, 03_daily_profile.png, 04_temperature_response.png, 05_intensity_by_use.png, 06_time_alignment.png, 07_weather_missing.png


## Extended diagnostics & actions

1. **Electricity target profile:** 11,591,404.0 observations across 1,413.0 buildings; median=64, p99=1.54e+03, skewness=10.71. The distribution strong right-skew is present; zero readings represent 0.52% of rows. Action: benchmark native-target and log1p-target training, and report metrics separately for this meter.

2. **Chilledwater target profile:** 4,182,440.0 observations across 498.0 buildings; median=120, p99=5.84e+03, skewness=67.47. The distribution strong right-skew is present; zero readings represent 15.70% of rows. Action: benchmark native-target and log1p-target training, and report metrics separately for this meter.

3. **Steam target profile:** 2,708,713.0 observations across 324.0 buildings; median=258, p99=2.77e+04, skewness=38.37. The distribution strong right-skew is present; zero readings represent 12.81% of rows. Action: benchmark native-target and log1p-target training, and report metrics separately for this meter.

4. **Hotwater target profile:** 1,264,037.0 observations across 145.0 buildings; median=39.6, p99=3.68e+03, skewness=22.79. The distribution strong right-skew is present; zero readings represent 26.93% of rows. Action: benchmark native-target and log1p-target training, and report metrics separately for this meter.

5. **Electricity coverage risk:** 24 series have under 50% global-window coverage and 157 have under 80%; median coverage is 99.8%. Action: use coverage-aware evaluation, inspect short series, and avoid treating every building as equally observed.

6. **Chilledwater coverage risk:** 1 series have under 50% global-window coverage and 18 have under 80%; median coverage is 100.0%. Action: use coverage-aware evaluation, inspect short series, and avoid treating every building as equally observed.

7. **Steam coverage risk:** 4 series have under 50% global-window coverage and 12 have under 80%; median coverage is 99.9%. Action: use coverage-aware evaluation, inspect short series, and avoid treating every building as equally observed.

8. **Hotwater coverage risk:** 0 series have under 50% global-window coverage and 1 have under 80%; median coverage is 100.0%. Action: use coverage-aware evaluation, inspect short series, and avoid treating every building as equally observed.

9. **Weather feature `air_temperature` availability:** 0.1% missing. Action: fit imputation inside each training fold and verify that the same feature is available at inference time.

10. **Electricity outlier concentration:** 359 of 1413 building series contain at least one flagged observation; the maximum within-building flagged share is 22.10%. Action: inspect high-rate buildings individually and run a sensitivity experiment rather than deleting all flags.

11. **Chilledwater outlier concentration:** 109 of 498 building series contain at least one flagged observation; the maximum within-building flagged share is 43.93%. Action: inspect high-rate buildings individually and run a sensitivity experiment rather than deleting all flags.

12. **Steam outlier concentration:** 99 of 324 building series contain at least one flagged observation; the maximum within-building flagged share is 31.42%. Action: inspect high-rate buildings individually and run a sensitivity experiment rather than deleting all flags.

13. **Hotwater outlier concentration:** 45 of 145 building series contain at least one flagged observation; the maximum within-building flagged share is 46.00%. Action: inspect high-rate buildings individually and run a sensitivity experiment rather than deleting all flags.
