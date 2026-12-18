"""Training and cross-validation utilities for ASHRAE energy forecasting."""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from src.config import MODELS, RANDOM_SEED
from src.data import METER_NAMES, REPORTS, load_clean
from src.features import (
    build_features,
    get_feature_columns,
    make_sklearn_preprocessor,
    split_X_y_groups,
)

SPLIT_PATH = REPORTS / "building_split.json"

DEFAULT_RIDGE_PARAMS: dict[str, Any] = {
    "alpha": 1.0,
    "solver": "lsqr",
}

DEFAULT_RF_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "max_depth": 16,
    "min_samples_leaf": 20,
    "max_features": "sqrt",
    "max_samples": 100_000,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

RIDGE_TUNING_GRID: list[dict[str, Any]] = [
    {"alpha": a, "solver": "lsqr"} for a in (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
]

RF_TUNING_GRID: list[dict[str, Any]] = [
    {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 50, "max_features": "sqrt"},
    {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 50, "max_features": "sqrt"},
    {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 100, "max_features": 0.5},
    {"n_estimators": 100, "max_depth": 16, "min_samples_leaf": 50, "max_features": 0.5},
    {"n_estimators": 100, "max_depth": 20, "min_samples_leaf": 20, "max_features": "sqrt"},
    {"n_estimators": 150, "max_depth": 12, "min_samples_leaf": 50, "max_features": 0.35},
]


def load_building_split(path: Path = SPLIT_PATH) -> dict[str, Any]:
    """Load the locked 80/20 building split JSON created in Step 04."""
    return json.loads(path.read_text(encoding="utf-8"))


def safe_expm1(z: np.ndarray) -> np.ndarray:
    """Invert ``log1p`` safely without overflow or physically impossible negative readings."""
    return np.expm1(np.clip(z, -1.0, 20.0)).clip(min=0.0)


def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Logarithmic Error on non-negative readings."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    return float(np.sqrt(np.mean((np.log1p(y_t) - np.log1p(y_p)) ** 2)))


def score_predictions(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    groups: pd.Series | np.ndarray | None = None,
) -> dict[str, float]:
    """Compute RMSLE, RMSE, MAE, R2, and optional building-level macro RMSLE."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    err = y_t - y_p

    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    out = {
        "rmsle": rmsle(y_t, y_p),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(r2),
    }

    if groups is not None:
        sq_log_err = (np.log1p(y_t) - np.log1p(y_p)) ** 2
        per_b = pd.Series(sq_log_err).groupby(np.asarray(groups)).mean()
        out["macro_building_rmsle"] = float(np.sqrt(per_b).mean())
    return out


def group_mean_baseline_fit(X: pd.DataFrame, y: np.ndarray) -> dict[str, Any]:
    """Learn training-fold mean target by ``(primary_use, hour)`` with fallbacks."""
    frame = pd.DataFrame(
        {
            "primary_use": X["primary_use"].astype(str),
            "hour": X["hour"].to_numpy(),
            "y": np.asarray(y, dtype=np.float64),
        }
    )
    return {
        "group_means": frame.groupby(["primary_use", "hour"])["y"].mean(),
        "hour_means": frame.groupby("hour")["y"].mean(),
        "global_mean": float(frame["y"].mean()),
    }


def group_mean_baseline_predict(baseline: dict[str, Any], X_val: pd.DataFrame) -> np.ndarray:
    """Predict using ``(primary_use, hour)`` mean, falling back to hour then global mean."""
    keys = pd.MultiIndex.from_arrays(
        [X_val["primary_use"].astype(str), X_val["hour"].to_numpy()]
    )
    preds = baseline["group_means"].reindex(keys).to_numpy(dtype=np.float64, copy=True)
    missing = np.isnan(preds)
    if missing.any():
        hour_fallback = X_val["hour"].map(baseline["hour_means"]).to_numpy(dtype=np.float64)
        preds[missing] = hour_fallback[missing]
        more_missing = np.isnan(preds)
        preds[more_missing] = baseline["global_mean"]
    return preds


def make_pipeline(
    model_name: str,
    num_cols: list[str],
    cat_cols: list[str],
    params: dict[str, Any] | None = None,
    *,
    n_train_rows: int | None = None,
    min_frequency: int | None = 10,
) -> Pipeline:
    """Build a fresh fold-safe sklearn Pipeline for ``ridge`` or ``rf``."""
    if model_name == "ridge":
        cfg = {**DEFAULT_RIDGE_PARAMS, **(params or {})}
        return Pipeline(
            [
                (
                    "prep",
                    make_sklearn_preprocessor(
                        num_cols, cat_cols, scale=True, min_frequency=min_frequency
                    ),
                ),
                ("model", Ridge(**cfg)),
            ]
        )

    if model_name == "rf":
        cfg = {**DEFAULT_RF_PARAMS, **(params or {})}
        # Avoid ValueError when n_train_rows < max_samples (e.g. small subsets / unit tests)
        if (
            n_train_rows is not None
            and isinstance(cfg.get("max_samples"), int)
            and cfg["max_samples"] >= n_train_rows
        ):
            cfg["max_samples"] = None
        return Pipeline(
            [
                (
                    "prep",
                    make_sklearn_preprocessor(
                        num_cols, cat_cols, scale=False, min_frequency=min_frequency
                    ),
                ),
                ("model", RandomForestRegressor(**cfg)),
            ]
        )

    raise ValueError(f"Unknown model_name {model_name!r}; expected 'ridge' or 'rf'.")


def describe_complexity(model_name: str, fitted: Any) -> dict[str, Any]:
    """Summarize model complexity for comparison tables (PDF Slide 03)."""
    if model_name == "baseline":
        return {"n_lookup_groups": int(len(fitted["group_means"]))}
    est = fitted.named_steps["model"]
    if model_name == "ridge":
        return {"n_coefficients": int(est.coef_.size)}
    if model_name == "rf":
        total_nodes = sum(int(t.tree_.node_count) for t in est.estimators_)
        max_depth_seen = max(int(t.tree_.max_depth) for t in est.estimators_)
        return {
            "n_estimators": int(len(est.estimators_)),
            "total_tree_nodes": total_nodes,
            "max_depth_seen": max_depth_seen,
        }
    return {}


def cross_validate_model(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    model_name: str,
    *,
    params: dict[str, Any] | None = None,
    n_splits: int = 5,
    use_log1p: bool = True,
    drop_train_mask: pd.Series | np.ndarray | None = None,
    min_frequency: int | None = 10,
) -> dict[str, Any]:
    """Run GroupKFold CV by ``building_id`` for ``baseline``, ``ridge``, or ``rf``.

    ``drop_train_mask`` (boolean Series/array aligned to ``X``) drops flagged rows from
    **training folds only** while always scoring on 100% of validation rows (used for
    the outlier sensitivity experiment).
    """
    if model_name not in ("baseline", "ridge", "rf"):
        raise ValueError(f"Unknown model_name {model_name!r}; expected 'baseline', 'ridge', or 'rf'.")

    num_cols, cat_cols = get_feature_columns(X)
    mask_arr = np.asarray(drop_train_mask, dtype=bool) if drop_train_mask is not None else None
    gkf = GroupKFold(n_splits=n_splits)

    fold_metrics: list[dict[str, float]] = []
    fit_times: list[float] = []
    predict_times: list[float] = []
    last_complexity: dict[str, Any] = {}

    for tr_idx, va_idx in gkf.split(X, y, groups=groups):
        tr_b = set(groups.iloc[tr_idx].unique())
        va_b = set(groups.iloc[va_idx].unique())
        assert tr_b.isdisjoint(va_b), "GroupKFold leaked building_id across train and val!"

        if mask_arr is not None:
            tr_idx = tr_idx[~mask_arr[tr_idx]]

        X_tr = X.iloc[tr_idx]
        y_tr_raw = y.iloc[tr_idx].to_numpy(dtype=np.float64)
        y_tr = np.log1p(y_tr_raw) if use_log1p else y_tr_raw

        X_va = X.iloc[va_idx]
        y_va = y.iloc[va_idx]

        t0 = time.perf_counter()
        if model_name == "baseline":
            fitted = group_mean_baseline_fit(X_tr, y_tr)
        else:
            fitted = make_pipeline(
                model_name,
                num_cols,
                cat_cols,
                params=params,
                n_train_rows=len(X_tr),
                min_frequency=min_frequency,
            )
            fitted.fit(X_tr, y_tr)
        fit_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        if model_name == "baseline":
            raw_preds = group_mean_baseline_predict(fitted, X_va)
        else:
            raw_preds = fitted.predict(X_va)
        preds = safe_expm1(raw_preds) if use_log1p else np.clip(raw_preds, 0.0, None)
        predict_times.append(time.perf_counter() - t1)

        fold_metrics.append(score_predictions(y_va, preds, groups=groups.iloc[va_idx]))
        last_complexity = describe_complexity(model_name, fitted)

    summary: dict[str, Any] = {
        "model": model_name,
        "use_log1p": use_log1p,
        "n_splits": n_splits,
        "n_features": int(X.shape[1]),
        "fit_seconds_mean": round(float(np.mean(fit_times)), 3),
        "predict_seconds_mean": round(float(np.mean(predict_times)), 3),
        "total_cv_seconds": round(float(np.sum(fit_times) + np.sum(predict_times)), 2),
        "complexity": last_complexity,
    }
    for key in fold_metrics[0]:
        vals = [m[key] for m in fold_metrics]
        summary[f"{key}_mean"] = float(np.mean(vals))
        summary[f"{key}_std"] = float(np.std(vals))
    return summary


def run_default_benchmark(
    meters: tuple[int, ...] = (3, 2, 1, 0),
    n_splits: int = 5,
    save_path: Path | None = REPORTS / "modeling_baseline_comparison.json",
) -> dict[str, Any]:
    """Run 5-fold GroupKFold default benchmarks and controlled experiments per meter.

    Compares ``baseline``, ``ridge``, and ``rf`` on ``log1p(y)``, plus:
    1. Target-transform experiment: ``log1p(y)`` vs native ``y`` (for Ridge and RF).
    2. Outlier sensitivity: training RF with vs without ``is_outlier`` rows in train folds.
    """
    split = load_building_split()
    dev_ids = set(split["dev_building_ids"])
    results: dict[str, Any] = {
        "random_seed": RANDOM_SEED,
        "n_splits": n_splits,
        "default_ridge_params": DEFAULT_RIDGE_PARAMS,
        "default_rf_params": DEFAULT_RF_PARAMS,
        "meters": {},
    }

    for meter in meters:
        name = METER_NAMES[meter]
        df = load_clean(meter=meter)
        dev_df = df[df["building_id"].isin(dev_ids)].reset_index(drop=True)
        del df
        gc.collect()

        is_outlier = dev_df["is_outlier"].to_numpy(dtype=bool)
        feat_df = build_features(dev_df)
        X, y, groups = split_X_y_groups(feat_df)
        del dev_df, feat_df
        gc.collect()

        # Default comparison on log1p(y)
        res_base = cross_validate_model(X, y, groups, "baseline", n_splits=n_splits, use_log1p=True)
        res_ridge = cross_validate_model(X, y, groups, "ridge", n_splits=n_splits, use_log1p=True)
        res_rf = cross_validate_model(X, y, groups, "rf", n_splits=n_splits, use_log1p=True)

        # Controlled experiment 1: native target (no log1p)
        res_ridge_native = cross_validate_model(
            X, y, groups, "ridge", n_splits=n_splits, use_log1p=False
        )
        res_rf_native = cross_validate_model(
            X, y, groups, "rf", n_splits=n_splits, use_log1p=False
        )

        # Controlled experiment 2: drop is_outlier rows from training folds only
        res_rf_no_out = cross_validate_model(
            X,
            y,
            groups,
            "rf",
            n_splits=n_splits,
            use_log1p=True,
            drop_train_mask=is_outlier,
        )

        results["meters"][name] = {
            "meter_code": meter,
            "dev_rows": int(len(X)),
            "dev_buildings": int(groups.nunique()),
            "outlier_rows_in_dev": int(is_outlier.sum()),
            "models": {
                "baseline_log1p": res_base,
                "ridge_log1p": res_ridge,
                "rf_log1p": res_rf,
            },
            "experiments": {
                "ridge_native": res_ridge_native,
                "rf_native": res_rf_native,
                "rf_log1p_drop_train_outliers": res_rf_no_out,
            },
        }

        print(
            f"[{name:12s}] Base={res_base['rmsle_mean']:.4f} | "
            f"Ridge={res_ridge['rmsle_mean']:.4f} (native={res_ridge_native['rmsle_mean']:.4f}) | "
            f"RF={res_rf['rmsle_mean']:.4f} (native={res_rf_native['rmsle_mean']:.4f}, "
            f"no_out={res_rf_no_out['rmsle_mean']:.4f})",
            flush=True,
        )

        # Checkpoint after each meter so partial progress is never lost
        if save_path is not None:
            save_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

        del X, y, groups, is_outlier
        gc.collect()

    if save_path is not None:
        print("Saved:", save_path, flush=True)
    return results



def _aggregate_trial_folds(
    model_name: str,
    params: dict[str, Any],
    fold_metrics: list[dict[str, float]],
    fit_times: list[float],
    predict_times: list[float],
    complexity: dict[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "model": model_name,
        "params": params,
        "fit_seconds_mean": round(float(np.mean(fit_times)), 3),
        "predict_seconds_mean": round(float(np.mean(predict_times)), 3),
        "complexity": complexity,
    }
    for key in fold_metrics[0]:
        vals = [m[key] for m in fold_metrics]
        out[f"{key}_mean"] = float(np.mean(vals))
        out[f"{key}_std"] = float(np.std(vals))
    return out


def run_hyperparameter_tuning(
    meters: tuple[int, ...] = (3, 2, 1, 0),
    n_splits: int = 5,
    save_path: Path | None = REPORTS / "tuning_results.json",
    baseline_path: Path = REPORTS / "modeling_baseline_comparison.json",
) -> dict[str, Any]:
    """Tune Ridge and RandomForest on 5-fold GroupKFold (dev buildings only).

    Pre-transforms each fold's training/validation matrices once per fold (strictly fit
    on ``X_train`` only) to evaluate the full Ridge and RF search grids efficiently and
    with bounded RAM.
    """
    split = load_building_split()
    dev_ids = set(split["dev_building_ids"])
    baseline_data = (
        json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}
    )

    results: dict[str, Any] = {
        "random_seed": RANDOM_SEED,
        "n_splits": n_splits,
        "ridge_grid": RIDGE_TUNING_GRID,
        "rf_grid": RF_TUNING_GRID,
        "meters": {},
    }

    for meter in meters:
        name = METER_NAMES[meter]
        df = load_clean(meter=meter)
        dev_df = df[df["building_id"].isin(dev_ids)].reset_index(drop=True)
        del df
        gc.collect()

        feat_df = build_features(dev_df)
        X, y, groups = split_X_y_groups(feat_df)
        del dev_df, feat_df
        gc.collect()

        num_cols, cat_cols = get_feature_columns(X)
        gkf = GroupKFold(n_splits=n_splits)

        ridge_folds: list[list[dict[str, float]]] = [[] for _ in RIDGE_TUNING_GRID]
        ridge_fit_t: list[list[float]] = [[] for _ in RIDGE_TUNING_GRID]
        ridge_pred_t: list[list[float]] = [[] for _ in RIDGE_TUNING_GRID]
        ridge_comp: list[dict[str, Any]] = [{} for _ in RIDGE_TUNING_GRID]

        rf_folds: list[list[dict[str, float]]] = [[] for _ in RF_TUNING_GRID]
        rf_fit_t: list[list[float]] = [[] for _ in RF_TUNING_GRID]
        rf_pred_t: list[list[float]] = [[] for _ in RF_TUNING_GRID]
        rf_comp: list[dict[str, Any]] = [{} for _ in RF_TUNING_GRID]

        for tr_idx, va_idx in gkf.split(X, y, groups=groups):
            tr_b = set(groups.iloc[tr_idx].unique())
            va_b = set(groups.iloc[va_idx].unique())
            assert tr_b.isdisjoint(va_b), "GroupKFold leaked building_id across train and val!"

            X_tr_raw, X_va_raw = X.iloc[tr_idx], X.iloc[va_idx]
            y_tr = np.log1p(y.iloc[tr_idx].to_numpy(dtype=np.float64))
            y_va = y.iloc[va_idx]
            g_va = groups.iloc[va_idx]

            # --- Ridge trials (fit scaled preprocessor ONCE for this fold) ---
            prep_r = make_sklearn_preprocessor(num_cols, cat_cols, scale=True)
            X_tr_r = np.asarray(prep_r.fit_transform(X_tr_raw), dtype=np.float32)
            X_va_r = np.asarray(prep_r.transform(X_va_raw), dtype=np.float32)

            for i, cfg in enumerate(RIDGE_TUNING_GRID):
                t0 = time.perf_counter()
                est = Ridge(**cfg)
                est.fit(X_tr_r, y_tr)
                ridge_fit_t[i].append(time.perf_counter() - t0)

                t1 = time.perf_counter()
                preds = safe_expm1(est.predict(X_va_r))
                ridge_pred_t[i].append(time.perf_counter() - t1)

                ridge_folds[i].append(score_predictions(y_va, preds, groups=g_va))
                ridge_comp[i] = {"n_coefficients": int(est.coef_.size)}

            del prep_r, X_tr_r, X_va_r
            gc.collect()

            # --- RF trials (fit unscaled preprocessor ONCE for this fold) ---
            prep_f = make_sklearn_preprocessor(num_cols, cat_cols, scale=False)
            X_tr_f = np.asarray(prep_f.fit_transform(X_tr_raw), dtype=np.float32)
            X_va_f = np.asarray(prep_f.transform(X_va_raw), dtype=np.float32)

            for i, grid_cfg in enumerate(RF_TUNING_GRID):
                cfg = {**DEFAULT_RF_PARAMS, **grid_cfg}
                if isinstance(cfg.get("max_samples"), int) and cfg["max_samples"] >= len(X_tr_f):
                    cfg["max_samples"] = None

                t0 = time.perf_counter()
                est = RandomForestRegressor(**cfg)
                est.fit(X_tr_f, y_tr)
                rf_fit_t[i].append(time.perf_counter() - t0)

                t1 = time.perf_counter()
                preds = safe_expm1(est.predict(X_va_f))
                rf_pred_t[i].append(time.perf_counter() - t1)

                rf_folds[i].append(score_predictions(y_va, preds, groups=g_va))
                rf_comp[i] = {
                    "n_estimators": int(len(est.estimators_)),
                    "total_tree_nodes": sum(int(t.tree_.node_count) for t in est.estimators_),
                    "max_depth_seen": max(int(t.tree_.max_depth) for t in est.estimators_),
                }

            del prep_f, X_tr_f, X_va_f
            gc.collect()

        ridge_trials = [
            _aggregate_trial_folds(
                "ridge", cfg, ridge_folds[i], ridge_fit_t[i], ridge_pred_t[i], ridge_comp[i]
            )
            for i, cfg in enumerate(RIDGE_TUNING_GRID)
        ]
        rf_trials = [
            _aggregate_trial_folds(
                "rf",
                {**DEFAULT_RF_PARAMS, **cfg},
                rf_folds[i],
                rf_fit_t[i],
                rf_pred_t[i],
                rf_comp[i],
            )
            for i, cfg in enumerate(RF_TUNING_GRID)
        ]

        best_ridge = min(ridge_trials, key=lambda r: r["rmsle_mean"])
        best_rf = min(rf_trials, key=lambda r: r["rmsle_mean"])
        winner = best_rf if best_rf["rmsle_mean"] <= best_ridge["rmsle_mean"] else best_ridge

        base_m = baseline_data.get("meters", {}).get(name, {}).get("models", {})
        default_ridge_rmsle = base_m.get("ridge_log1p", {}).get("rmsle_mean")
        default_rf_rmsle = base_m.get("rf_log1p", {}).get("rmsle_mean")

        results["meters"][name] = {
            "meter_code": meter,
            "dev_rows": int(len(X)),
            "dev_buildings": int(groups.nunique()),
            "default_ridge_rmsle": default_ridge_rmsle,
            "best_ridge": best_ridge,
            "default_rf_rmsle": default_rf_rmsle,
            "best_rf": best_rf,
            "selected_winner": {
                "model": winner["model"],
                "params": winner["params"],
                "rmsle_mean": winner["rmsle_mean"],
                "rmsle_std": winner["rmsle_std"],
                "macro_building_rmsle_mean": winner["macro_building_rmsle_mean"],
                "rmse_mean": winner["rmse_mean"],
                "mae_mean": winner["mae_mean"],
                "r2_mean": winner["r2_mean"],
            },
            "ridge_trials": ridge_trials,
            "rf_trials": rf_trials,
        }

        print(
            f"[{name:12s}] Ridge: def={default_ridge_rmsle:.4f} -> best={best_ridge['rmsle_mean']:.4f} "
            f"(alpha={best_ridge['params']['alpha']}) | "
            f"RF: def={default_rf_rmsle:.4f} -> best={best_rf['rmsle_mean']:.4f} "
            f"(depth={best_rf['params']['max_depth']}, leaf={best_rf['params']['min_samples_leaf']}, "
            f"feat={best_rf['params']['max_features']}, trees={best_rf['params']['n_estimators']}) | "
            f"WINNER={winner['model']}",
            flush=True,
        )

        if save_path is not None:
            save_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

        del X, y, groups
        gc.collect()

    if save_path is not None:
        print("Saved:", save_path, flush=True)
    return results


def make_full_regressor(
    model_name: str,
    num_cols: list[str],
    cat_cols: list[str],
    params: dict[str, Any] | None = None,
    *,
    n_train_rows: int | None = None,
    min_frequency: int | None = 10,
) -> TransformedTargetRegressor:
    """Wrap the preprocessing+model pipeline with ``log1p`` / ``safe_expm1`` target scaling.

    Calling ``.predict(X)`` returns predictions directly in real energy units (never negative).
    """
    pipe = make_pipeline(
        model_name,
        num_cols,
        cat_cols,
        params=params,
        n_train_rows=n_train_rows,
        min_frequency=min_frequency,
    )
    return TransformedTargetRegressor(
        regressor=pipe,
        func=np.log1p,
        inverse_func=safe_expm1,
        check_inverse=False,
    )


def select_best_configs(
    baseline_path: Path = REPORTS / "modeling_baseline_comparison.json",
    tuning_path: Path = REPORTS / "tuning_results.json",
) -> dict[str, dict[str, Any]]:
    """Pick the lowest-RMSLE config per meter across default and tuned Ridge/RF runs."""
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    tuned = json.loads(tuning_path.read_text(encoding="utf-8"))

    selected: dict[str, dict[str, Any]] = {}
    for meter_name, t_entry in tuned["meters"].items():
        b_models = base["meters"][meter_name]["models"]
        candidates = [
            {
                "label": "default_ridge",
                "model": "ridge",
                "params": base["default_ridge_params"],
                "rmsle_mean": b_models["ridge_log1p"]["rmsle_mean"],
                "rmsle_std": b_models["ridge_log1p"]["rmsle_std"],
                "rmse_mean": b_models["ridge_log1p"]["rmse_mean"],
                "mae_mean": b_models["ridge_log1p"]["mae_mean"],
                "r2_mean": b_models["ridge_log1p"]["r2_mean"],
                "macro_building_rmsle_mean": b_models["ridge_log1p"]["macro_building_rmsle_mean"],
            },
            {
                "label": "default_rf",
                "model": "rf",
                "params": base["default_rf_params"],
                "rmsle_mean": b_models["rf_log1p"]["rmsle_mean"],
                "rmsle_std": b_models["rf_log1p"]["rmsle_std"],
                "rmse_mean": b_models["rf_log1p"]["rmse_mean"],
                "mae_mean": b_models["rf_log1p"]["mae_mean"],
                "r2_mean": b_models["rf_log1p"]["r2_mean"],
                "macro_building_rmsle_mean": b_models["rf_log1p"]["macro_building_rmsle_mean"],
            },
            {
                "label": "tuned_ridge",
                "model": "ridge",
                "params": t_entry["best_ridge"]["params"],
                "rmsle_mean": t_entry["best_ridge"]["rmsle_mean"],
                "rmsle_std": t_entry["best_ridge"]["rmsle_std"],
                "rmse_mean": t_entry["best_ridge"]["rmse_mean"],
                "mae_mean": t_entry["best_ridge"]["mae_mean"],
                "r2_mean": t_entry["best_ridge"]["r2_mean"],
                "macro_building_rmsle_mean": t_entry["best_ridge"]["macro_building_rmsle_mean"],
            },
            {
                "label": "tuned_rf",
                "model": "rf",
                "params": t_entry["best_rf"]["params"],
                "rmsle_mean": t_entry["best_rf"]["rmsle_mean"],
                "rmsle_std": t_entry["best_rf"]["rmsle_std"],
                "rmse_mean": t_entry["best_rf"]["rmse_mean"],
                "mae_mean": t_entry["best_rf"]["mae_mean"],
                "r2_mean": t_entry["best_rf"]["r2_mean"],
                "macro_building_rmsle_mean": t_entry["best_rf"]["macro_building_rmsle_mean"],
            },
        ]
        winner = min(candidates, key=lambda c: c["rmsle_mean"])
        selected[meter_name] = {
            "meter_code": t_entry["meter_code"],
            **winner,
        }
    return selected


def fit_and_save_final_models(
    models_dir: Path = MODELS,
    manifest_path: Path = REPORTS / "model_manifest.json",
    diag_fig_path: Path | None = REPORTS / "figures" / "modeling_actual_vs_pred.png",
) -> dict[str, Any]:
    """Refit the winning pipeline per meter on 100% of dev buildings and save to ``models/``.

    Also writes ``reports/model_manifest.json`` (schema & contract for Steps 06-08) and
    optionally saves a 4-panel Fold-0 Actual-vs-Predicted sanity chart.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    split = load_building_split()
    dev_ids = set(split["dev_building_ids"])
    holdout_ids = set(split["holdout_building_ids"])
    assert dev_ids.isdisjoint(holdout_ids), "Dev and holdout building IDs overlap!"

    selected = select_best_configs()
    manifest: dict[str, Any] = {
        "random_seed": RANDOM_SEED,
        "target_col": "meter_reading",
        "target_transform": "log1p / safe_expm1 (wrapped in TransformedTargetRegressor)",
        "split_file": "reports/building_split.json",
        "n_dev_buildings": len(dev_ids),
        "n_holdout_buildings": len(holdout_ids),
        "meters": {},
    }

    diag_samples: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for meter_code in (0, 1, 2, 3):
        meter_name = METER_NAMES[meter_code]
        choice = selected[meter_name]

        df = load_clean(meter=meter_code)
        dev_df = df[df["building_id"].isin(dev_ids)].reset_index(drop=True)
        del df
        gc.collect()

        assert set(dev_df["building_id"].unique()).isdisjoint(holdout_ids)
        feat_df = build_features(dev_df)
        X, y, groups = split_X_y_groups(feat_df)
        num_cols, cat_cols = get_feature_columns(X)

        # Quick Fold-0 diagnostic sample for Actual vs Predicted chart
        if diag_fig_path is not None:
            tr_idx, va_idx = next(GroupKFold(n_splits=5).split(X, y, groups=groups))
            diag_reg = make_full_regressor(
                choice["model"],
                num_cols,
                cat_cols,
                params=choice["params"],
                n_train_rows=len(tr_idx),
            )
            diag_reg.fit(X.iloc[tr_idx], y.iloc[tr_idx].to_numpy(dtype=np.float64))
            va_preds = diag_reg.predict(X.iloc[va_idx])
            va_true = y.iloc[va_idx].to_numpy(dtype=np.float64)
            fold0_rmsle = rmsle(va_true, va_preds)
            rng = np.random.default_rng(RANDOM_SEED)
            take = rng.choice(len(va_true), size=min(15_000, len(va_true)), replace=False)
            diag_samples[meter_name] = (va_true[take], va_preds[take], fold0_rmsle)
            del diag_reg, va_preds, va_true
            gc.collect()

        # Refit final model on 100% of Dev buildings
        t0 = time.perf_counter()
        final_reg = make_full_regressor(
            choice["model"],
            num_cols,
            cat_cols,
            params=choice["params"],
            n_train_rows=len(X),
        )
        final_reg.fit(X, y.to_numpy(dtype=np.float64))
        fit_sec = round(time.perf_counter() - t0, 2)

        model_file = models_dir / f"model_meter_{meter_code}_{meter_name}.joblib"
        joblib.dump(final_reg, model_file, compress=3)
        size_mb = round(model_file.stat().st_size / (1024 * 1024), 2)

        # Reload round-trip verification
        reloaded = joblib.load(model_file)
        sample_preds = reloaded.predict(X.iloc[:5])
        assert np.all(np.isfinite(sample_preds)) and np.all(sample_preds >= 0.0)
        assert np.allclose(sample_preds, final_reg.predict(X.iloc[:5]), rtol=1e-5, atol=1e-5)

        manifest["meters"][meter_name] = {
            "meter_code": meter_code,
            "model_file": f"models/{model_file.name}",
            "model_size_mb": size_mb,
            "selected_label": choice["label"],
            "model_family": choice["model"],
            "params": choice["params"],
            "dev_rows": int(len(X)),
            "dev_buildings": int(groups.nunique()),
            "final_fit_seconds": fit_sec,
            "cv_metrics": {
                "rmsle_mean": round(choice["rmsle_mean"], 4),
                "rmsle_std": round(choice["rmsle_std"], 4),
                "macro_building_rmsle_mean": round(choice["macro_building_rmsle_mean"], 4),
                "rmse_mean": round(choice["rmse_mean"], 2),
                "mae_mean": round(choice["mae_mean"], 2),
                "r2_mean": round(choice["r2_mean"], 4),
            },
            "feature_columns": list(X.columns),
            "numeric_columns": num_cols,
            "categorical_columns": cat_cols,
            "allowed_primary_use": sorted(X["primary_use"].dropna().astype(str).unique().tolist()),
            "allowed_site_id": sorted(int(s) for s in X["site_id"].dropna().unique()),
            "complexity": describe_complexity(choice["model"], final_reg.regressor_),
        }

        print(
            f"[{meter_name:12s}] Saved {model_file.name} ({size_mb:.2f} MB) | "
            f"{choice['label']} | CV RMSLE={choice['rmsle_mean']:.4f} | fit={fit_sec:.1f}s",
            flush=True,
        )

        del dev_df, feat_df, X, y, groups, final_reg, reloaded
        gc.collect()

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Saved manifest:", manifest_path, flush=True)

    if diag_fig_path is not None and diag_samples:
        import matplotlib.pyplot as plt

        diag_fig_path.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        for ax, m_name in zip(axes, ("electricity", "chilledwater", "steam", "hotwater")):
            yt, yp, f0_rmsle = diag_samples[m_name]
            lt, lp = np.log1p(yt), np.log1p(yp)
            ax.scatter(lt, lp, s=4, alpha=0.15)
            hi = max(float(lt.max()), float(lp.max()), 1.0)
            ax.plot([0, hi], [0, hi], "r--", lw=1.2, label="ideal")
            ax.set_title(f"{m_name}\n({selected[m_name]['label']}, fold0={f0_rmsle:.3f})")
            ax.set_xlabel("Actual log1p(reading)")
            ax.set_ylabel("Predicted log1p(reading)")
            ax.grid(alpha=0.25)
        fig.suptitle("Selected Model Sanity Check: Actual vs Predicted (Fold 0, Unseen Buildings)", y=1.04)
        fig.tight_layout()
        fig.savefig(diag_fig_path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print("Saved diagnostic figure:", diag_fig_path, flush=True)

    return manifest
