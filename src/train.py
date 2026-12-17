"""Training and cross-validation utilities for ASHRAE energy forecasting."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from src.config import RANDOM_SEED
from src.data import REPORTS
from src.features import get_feature_columns, make_lgbm_preprocessor

SPLIT_PATH = REPORTS / "building_split.json"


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


def cv_lgbm_log1p(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    *,
    n_splits: int = 5,
    lgbm_params: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Run GroupKFold CV with LightGBM trained on ``log1p(y)``."""
    num_cols, cat_cols = get_feature_columns(X)
    params: dict[str, Any] = {
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
        "verbose": -1,
    }
    if lgbm_params:
        params.update(lgbm_params)

    gkf = GroupKFold(n_splits=n_splits)
    fold_metrics: list[dict[str, float]] = []
    t0 = time.perf_counter()

    for tr_idx, va_idx in gkf.split(X, y, groups=groups):
        tr_b = set(groups.iloc[tr_idx].unique())
        va_b = set(groups.iloc[va_idx].unique())
        assert tr_b.isdisjoint(va_b), "GroupKFold leaked building_id across train and val!"

        pipe = Pipeline(
            [
                ("prep", make_lgbm_preprocessor(num_cols, cat_cols)),
                ("model", LGBMRegressor(**params)),
            ]
        )
        pipe.fit(
            X.iloc[tr_idx],
            np.log1p(y.iloc[tr_idx].to_numpy(dtype=np.float64)),
            model__categorical_feature=cat_cols,
        )
        preds = safe_expm1(pipe.predict(X.iloc[va_idx]))
        fold_metrics.append(score_predictions(y.iloc[va_idx], preds, groups=groups.iloc[va_idx]))

    elapsed = time.perf_counter() - t0
    summary: dict[str, float] = {"n_features": float(X.shape[1]), "cv_seconds": round(elapsed, 2)}
    for key in fold_metrics[0]:
        vals = [m[key] for m in fold_metrics]
        summary[f"{key}_mean"] = float(np.mean(vals))
        summary[f"{key}_std"] = float(np.std(vals))
    return summary
