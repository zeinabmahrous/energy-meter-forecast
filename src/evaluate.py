"""Step 06: Model Evaluation, Error Analysis & Reliability (holdout buildings only).

Run from the project root:   python -m src.evaluate
Needs:  data/processed/holdout_clean.parquet   (made by python -m src.holdout)
        models/model_meter_*.joblib            (from the team)
Writes: reports/evaluation_results.json
        reports/evaluation_summary.csv
        reports/evaluation_worst_buildings.csv
        reports/figures/eval_*.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import METER_NAMES
from src.features import build_features, split_X_y_groups
from src.train import score_predictions

HOLDOUT = ROOT / "data" / "processed" / "holdout_clean.parquet"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
MANIFEST = REPORTS / "model_manifest.json"
SEED = 42
PLOT_SAMPLE = 20_000


def make_figures(name, y_true, y_pred, meta, metrics):
    """Three figures per meter: actual vs predicted, residuals, error by building."""
    rng = np.random.default_rng(SEED)
    take = rng.choice(len(y_true), size=min(PLOT_SAMPLE, len(y_true)), replace=False)
    lt, lp = np.log1p(y_true[take]), np.log1p(y_pred[take])
    resid_log = np.log1p(y_true) - np.log1p(y_pred)  # + means model UNDER-predicts

    # 1) actual vs predicted (log scale)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(lt, lp, s=4, alpha=0.15)
    hi = max(lt.max(), lp.max(), 1.0)
    ax.plot([0, hi], [0, hi], "r--", lw=1.2, label="perfect prediction")
    ax.set_xlabel("Actual log1p(reading)")
    ax.set_ylabel("Predicted log1p(reading)")
    ax.set_title(f"{name}: actual vs predicted\nRMSLE={metrics['rmsle']:.3f}  R2={metrics['r2']:.3f}")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGS / f"eval_{name}_actual_vs_pred.png", dpi=140)
    plt.close(fig)

    # 2) residuals: vs predicted + histogram
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(lp, resid_log[take], s=4, alpha=0.15)
    axes[0].axhline(0, color="r", ls="--", lw=1.2)
    axes[0].set_xlabel("Predicted log1p(reading)")
    axes[0].set_ylabel("Residual = actual - predicted (log scale)")
    axes[0].set_title(f"{name}: residuals vs predicted")
    axes[0].grid(alpha=0.25)
    axes[1].hist(np.clip(resid_log, -6, 6), bins=80)
    axes[1].axvline(0, color="r", ls="--", lw=1.2)
    axes[1].set_xlabel("Residual (log scale, clipped to +-6)")
    axes[1].set_ylabel("Rows")
    axes[1].set_title(f"{name}: residual distribution")
    fig.tight_layout()
    fig.savefig(FIGS / f"eval_{name}_residuals.png", dpi=140)
    plt.close(fig)

    # 3) worst buildings
    per_b = (
        pd.DataFrame({"b": meta["building_id"].to_numpy(), "se": resid_log**2})
        .groupby("b")["se"]
        .mean()
        .pow(0.5)
        .sort_values(ascending=False)
    )
    top = per_b.head(10)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([str(i) for i in top.index][::-1], top.values[::-1])
    ax.set_xlabel("Building RMSLE")
    ax.set_ylabel("building_id")
    ax.set_title(f"{name}: 10 worst buildings")
    fig.tight_layout()
    fig.savefig(FIGS / f"eval_{name}_worst_buildings.png", dpi=140)
    plt.close(fig)
    return per_b


def main():
    t0 = time.time()
    for p in (HOLDOUT, MANIFEST):
        if not p.exists():
            sys.exit(f"ERROR: {p} not found.")
    FIGS.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    df_all = pd.read_parquet(HOLDOUT)
    print(f"Holdout rows: {len(df_all):,} | buildings: {df_all['building_id'].nunique()}")

    results, rows, worst_all = {}, [], []
    for code, name in METER_NAMES.items():
        mfile = MODELS / f"model_meter_{code}_{name}.joblib"
        if not mfile.exists():
            print(f"[{name}] model file missing, skipped: {mfile}")
            continue
        df = df_all[df_all["meter"] == code].reset_index(drop=True)
        if df.empty:
            print(f"[{name}] no holdout rows, skipped")
            continue

        info = manifest["meters"][name]
        feat = build_features(df)
        X, y, groups = split_X_y_groups(feat)
        X = X[info["feature_columns"]]  # same columns / order the model was trained with
        y_true = y.to_numpy(dtype=np.float64)

        model = joblib.load(mfile)
        y_pred = np.clip(model.predict(X), 0, None)

        metrics = score_predictions(y_true, y_pred, groups=groups.to_numpy())
        resid_log = np.log1p(y_true) - np.log1p(y_pred)

        # reliability: empirical 80% interval of the residual in log space
        q10, q90 = np.quantile(resid_log, [0.10, 0.90])
        within_2x = float(np.mean(np.abs(resid_log) <= np.log(2)))  # prediction within a factor of ~2
        bias = float(np.mean(resid_log))
        by_use = (
            pd.DataFrame({"use": df["primary_use"].astype(str), "se": resid_log**2})
            .groupby("use")["se"]
            .agg(["mean", "size"])
        )
        by_use["rmsle"] = np.sqrt(by_use["mean"])
        by_use = by_use[by_use["size"] >= 1000].sort_values("rmsle", ascending=False)
        by_month = pd.Series(resid_log**2).groupby(df["timestamp"].dt.month.to_numpy()).mean().pow(0.5)

        per_b = make_figures(name, y_true, y_pred, df[["building_id"]], metrics)
        w = per_b.head(10).rename("building_rmsle").reset_index()
        w.columns = ["building_id", "building_rmsle"]
        w.insert(0, "meter", name)
        worst_all.append(w)

        cv = info["cv_metrics"]
        results[name] = {
            "model": info["selected_label"],
            "rows": int(len(df)),
            "buildings": int(groups.nunique()),
            "holdout": {k: round(float(v), 4) for k, v in metrics.items()},
            "cv_on_dev_buildings": cv,
            "residual_bias_log": round(bias, 4),
            "residual_q10_q90_log": [round(float(q10), 3), round(float(q90), 3)],
            "share_within_factor_2": round(within_2x, 4),
            "rmsle_by_primary_use": {k: round(float(v), 3) for k, v in by_use["rmsle"].items()},
            "rmsle_by_month": {int(k): round(float(v), 3) for k, v in by_month.items()},
        }
        rows.append(
            {
                "meter": name,
                "model": info["selected_label"],
                "holdout_RMSLE": metrics["rmsle"],
                "CV_RMSLE": cv["rmsle_mean"],
                "holdout_MAE": metrics["mae"],
                "holdout_RMSE": metrics["rmse"],
                "holdout_R2": metrics["r2"],
                "CV_R2": cv["r2_mean"],
                "within_factor_2": within_2x,
            }
        )
        print(
            f"[{name:12s}] {info['selected_label']:12s} RMSLE={metrics['rmsle']:.3f} "
            f"(CV {cv['rmsle_mean']:.3f}) | MAE={metrics['mae']:.1f} | R2={metrics['r2']:.3f}"
        )
        del df, feat, X, y, model

    summary = pd.DataFrame(rows).round(4)
    summary.to_csv(REPORTS / "evaluation_summary.csv", index=False)
    if worst_all:
        pd.concat(worst_all).round(3).to_csv(REPORTS / "evaluation_worst_buildings.csv", index=False)
    (REPORTS / "evaluation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n", summary.to_string(index=False))
    print(f"\nDONE in {(time.time() - t0) / 60:.1f} min. Check reports/ and reports/figures/eval_*.png")


if __name__ == "__main__":
    main()
