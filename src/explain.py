"""Step 07: Explainable AI with SHAP (holdout buildings only).

Run from the project root:   python -m src.explain
Needs:  data/processed/holdout_clean.parquet, models/model_meter_*.joblib
Writes: reports/figures/xai_*.png, reports/xai_importance.csv, reports/xai_summary.json

How to read SHAP here: the models predict log1p(reading). A SHAP value is how much a
feature pushed the prediction UP (+) or DOWN (-) in log units. exp(value) is the
multiplicative effect: +0.69 means about x2, -0.69 means about x0.5.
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
import shap

from src.data import METER_NAMES
from src.features import build_features, split_X_y_groups
from src.train import safe_expm1

HOLDOUT = ROOT / "data" / "processed" / "holdout_clean.parquet"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
MANIFEST = REPORTS / "model_manifest.json"
SEED = 42
N_SAMPLE = 1500      # rows explained per meter (SHAP is slow on millions of rows)
N_BACKGROUND = 300   # reference rows for the linear (Ridge) explainer


def group_of(col: str) -> str:
    """Merge one-hot columns back into the original feature (primary_use_X -> primary_use)."""
    for base in ("primary_use", "site_id"):
        if col.startswith(base + "_"):
            return base
    return col


def explain_meter(code, name, df_all, manifest):
    mfile = MODELS / f"model_meter_{code}_{name}.joblib"
    if not mfile.exists():
        print(f"[{name}] model file missing, skipped")
        return None
    df = df_all[df_all["meter"] == code]
    if df.empty:
        print(f"[{name}] no holdout rows, skipped")
        return None

    info = manifest["meters"][name]
    sample = df.sample(n=min(N_SAMPLE, len(df)), random_state=SEED).reset_index(drop=True)
    X, y, _ = split_X_y_groups(build_features(sample))
    X = X[info["feature_columns"]]
    y_true = y.to_numpy(dtype=np.float64)

    # unwrap the saved model: TransformedTargetRegressor -> Pipeline(prep, model)
    model = joblib.load(mfile)
    pipe = model.regressor_
    pre, est = pipe.named_steps["prep"], pipe.named_steps["model"]
    Z = np.asarray(pre.transform(X), dtype=np.float64)
    names = list(pre.get_feature_names_out())
    pred_log = est.predict(Z)  # prediction on the log1p scale
    pred = safe_expm1(pred_log)

    # pick the right explainer for the model type
    if info["model_family"] == "rf":
        explainer = shap.TreeExplainer(est)
        sv = explainer.shap_values(Z, check_additivity=False)
    else:  # ridge
        explainer = shap.LinearExplainer(est, Z[:N_BACKGROUND])
        sv = explainer.shap_values(Z)
    sv = np.asarray(sv)
    base = float(np.ravel(explainer.expected_value)[0])

    # ---- group one-hot columns back into the original features ----
    groups = [group_of(c) for c in names]
    G = pd.DataFrame(sv, columns=groups).T.groupby(level=0).sum().T
    mean_abs = G.abs().mean().sort_values(ascending=False)
    share = 100 * mean_abs / mean_abs.sum()

    # ---- 1) global bar chart ----
    top = mean_abs.head(12)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh(top.index[::-1], top.values[::-1], color="#2c7fb8")
    ax.set_xlabel("Mean |SHAP value| (average push on log1p prediction)")
    ax.set_title(f"{name} ({info['selected_label']}): most important features")
    fig.tight_layout()
    fig.savefig(FIGS / f"xai_{name}_global_bar.png", dpi=140)
    plt.close(fig)

    # ---- 2) beeswarm (direction + size of each feature's effect) ----
    plt.figure()
    shap.summary_plot(sv, Z, feature_names=names, max_display=15, show=False)
    plt.title(f"{name}: SHAP beeswarm (red = high feature value)")
    plt.tight_layout()
    plt.savefig(FIGS / f"xai_{name}_beeswarm.png", dpi=140, bbox_inches="tight")
    plt.close("all")

    # ---- 3) dependence plots: compare with domain knowledge ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, feat in zip(axes, ("air_temperature", "hour")):
        if feat in names:
            j = names.index(feat)
            ax.scatter(X[feat].to_numpy(dtype=float), sv[:, j], s=6, alpha=0.3)
            ax.axhline(0, color="gray", lw=0.8)
            ax.set_xlabel(feat)
            ax.set_ylabel("SHAP value (push on log1p prediction)")
            ax.set_title(f"{name}: effect of {feat}")
            ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGS / f"xai_{name}_dependence.png", dpi=140)
    plt.close(fig)

    # ---- 4) local explanations for 3 individual predictions ----
    resid = np.abs(np.log1p(y_true) - pred_log)
    picks = {
        "high_prediction": int(np.argmax(pred_log)),
        "typical": int(np.argmin(np.abs(pred_log - np.median(pred_log)))),
        "worst_miss": int(np.argmax(resid)),
    }
    local_out = {}
    for tag, i in picks.items():
        contrib = G.iloc[i].sort_values(key=np.abs, ascending=False).head(8)
        labels = []
        for f in contrib.index:
            v = X.iloc[i][f] if f in X.columns else ""
            v = f"{v:.1f}" if isinstance(v, (float, np.floating)) else str(v)
            labels.append(f"{f} = {v}")
        colors = ["#d7301f" if c > 0 else "#2c7fb8" for c in contrib.values]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(labels[::-1], contrib.values[::-1], color=colors[::-1])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("SHAP value (red pushes prediction UP, blue pushes it DOWN)")
        ax.set_title(
            f"{name} - {tag.replace('_', ' ')}: predicted {pred[i]:,.0f} | actual {y_true[i]:,.0f}",
            fontsize=10,
        )
        fig.tight_layout()
        fig.savefig(FIGS / f"xai_{name}_local_{tag}.png", dpi=140)
        plt.close(fig)
        local_out[tag] = {
            "building_id": int(sample.loc[i, "building_id"]),
            "predicted": round(float(pred[i]), 2),
            "actual": round(float(y_true[i]), 2),
            "top_drivers": [
                {"feature": lab, "shap": round(float(c), 3), "factor": round(float(np.exp(c)), 2)}
                for lab, c in zip(labels, contrib.values)
            ],
        }

    print(f"[{name:12s}] top features: " + ", ".join(f"{k} ({v:.0f}%)" for k, v in share.head(5).items()))
    return {
        "model": info["selected_label"],
        "rows_explained": int(len(sample)),
        "base_value_log1p": round(base, 3),
        "top_features": {k: round(float(v), 4) for k, v in mean_abs.head(12).items()},
        "importance_share_pct": {k: round(float(v), 1) for k, v in share.head(12).items()},
        "local_examples": local_out,
    }


def main():
    t0 = time.time()
    for p in (HOLDOUT, MANIFEST):
        if not p.exists():
            sys.exit(f"ERROR: {p} not found.")
    FIGS.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    df_all = pd.read_parquet(HOLDOUT)

    summary, rows = {}, []
    for code, name in METER_NAMES.items():
        res = explain_meter(code, name, df_all, manifest)
        if res:
            summary[name] = res
            for f, v in res["top_features"].items():
                rows.append({"meter": name, "feature": f, "mean_abs_shap": v,
                             "share_pct": res["importance_share_pct"].get(f)})

    pd.DataFrame(rows).to_csv(REPORTS / "xai_importance.csv", index=False)
    (REPORTS / "xai_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE in {(time.time() - t0) / 60:.1f} min. Check reports/figures/xai_*.png")


if __name__ == "__main__":
    main()
