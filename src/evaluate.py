"""Evaluation metrics, rainfall-bucket error analysis, bootstrap CIs, SHAP, and plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)

from src.config import (
    DATE_COL,
    FIGURES_DIR,
    METRICS_PATH,
    RAINFALL_BUCKETS,
    RANDOM_SEED,
    REPORT_MD_PATH,
    REPORTS_DIR,
    STATION_NAME,
)
from src.models import TrainedModelBundle, TwoStageHurdleRegressor


def _bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Any,
    n_boot: int = 500,
    seed: int = RANDOM_SEED,
) -> tuple[float, float]:
    """Compute 95% percentile bootstrap confidence interval."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores[i] = metric_fn(y_true[idx], y_pred[idx])
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def compute_bucket_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, Any]]:
    """Compute MAE, RMSE, Bias, and count across Dry/Light/Moderate/Heavy rainfall buckets."""
    results: dict[str, dict[str, Any]] = {}
    for label, low, high, is_exact_zero in RAINFALL_BUCKETS:
        if is_exact_zero:
            mask = y_true == 0.0
        elif np.isinf(high):
            mask = y_true > low
        else:
            mask = (y_true > low) & (y_true <= high)

        count = int(mask.sum())
        if count == 0:
            results[label] = {"count": 0, "mae": None, "rmse": None, "bias": None}
            continue

        yt = y_true[mask]
        yp = y_pred[mask]
        results[label] = {
            "count": count,
            "mae": float(mean_absolute_error(yt, yp)),
            "rmse": float(root_mean_squared_error(yt, yp)),
            "bias": float(np.mean(yp - yt)),
        }
    return results


def evaluate_bundle(
    bundle: TrainedModelBundle,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate a trained model bundle on the held-out chronological test split."""
    y_pred = bundle.predict(X_test)
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(root_mean_squared_error(y_test, y_pred))
    bias = float(np.mean(y_pred - y_test))
    r2 = float(r2_score(y_test, y_pred))

    mae_ci = _bootstrap_ci(y_test, y_pred, mean_absolute_error)
    rmse_ci = _bootstrap_ci(y_test, y_pred, root_mean_squared_error)

    dry_mask = y_test == 0.0
    false_drizzle_rate = float(np.mean(y_pred[dry_mask] > 0.1)) if dry_mask.any() else 0.0
    dry_mae = float(mean_absolute_error(y_test[dry_mask], y_pred[dry_mask])) if dry_mask.any() else 0.0

    buckets = compute_bucket_metrics(y_test, y_pred)

    metrics: dict[str, Any] = {
        "model": bundle.name,
        "role": bundle.role,
        "params": bundle.params,
        "test_mae_mm": mae,
        "test_mae_ci95": [mae_ci[0], mae_ci[1]],
        "test_rmse_mm": rmse,
        "test_rmse_ci95": [rmse_ci[0], rmse_ci[1]],
        "test_bias_mm": bias,
        "test_r2": r2,
        "dry_false_drizzle_rate": false_drizzle_rate,
        "dry_mae_mm": dry_mae,
        "buckets": buckets,
    }

    if isinstance(bundle.model, TwoStageHurdleRegressor):
        p_rain = bundle.model.predict_proba(X_test)
        y_bin = (y_test > 0.0).astype(int)
        metrics["stage1_pr_auc"] = float(average_precision_score(y_bin, p_rain))
        metrics["stage1_roc_auc"] = float(roc_auc_score(y_bin, p_rain))

    return metrics, y_pred


def _save_eda_figure(raw_df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot zero-inflated rainfall distribution and monthly monsoon profile."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    rain_vals = raw_df["rain_mm"]
    dry_pct = float((rain_vals == 0.0).mean() * 100.0)
    pos_rain = rain_vals[rain_vals > 0.0]

    axes[0].hist(np.log1p(rain_vals), bins=35, color="#065A82", edgecolor="white", alpha=0.9)
    axes[0].set_title(f"Zero-Inflated Daily Rainfall ({STATION_NAME})\nDry Days = {dry_pct:.1f}%")
    axes[0].set_xlabel("log(1 + Rainfall [mm])")
    axes[0].set_ylabel("Number of Days")

    monthly = raw_df.assign(month=raw_df[DATE_COL].dt.month).groupby("month")["rain_mm"].mean()
    axes[1].bar(monthly.index, monthly.values, color="#1C7293", edgecolor="white")
    axes[1].set_title(
        f"Mean Daily Rainfall by Month (Positive Days Median={pos_rain.median():.1f} mm, Max={rain_vals.max():.1f} mm)"
    )
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Mean Daily Rain (mm)")
    axes[1].set_xticks(range(1, 13))

    fig.tight_layout()
    path = out_dir / "01_rainfall_distribution_eda.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _save_benchmark_figure(results: list[dict[str, Any]], out_dir: Path) -> Path:
    """Plot model comparison across Overall MAE, RMSE, and Heavy Rain (>50 mm) MAE."""
    df_res = pd.DataFrame(
        [
            {
                "Model": r["model"],
                "Overall MAE": r["test_mae_mm"],
                "Overall RMSE": r["test_rmse_mm"],
                "Heavy (>50 mm) MAE": r["buckets"]["Heavy (>50 mm)"]["mae"] or 0.0,
            }
            for r in results
        ]
    )
    melted = df_res.melt(id_vars="Model", var_name="Metric", value_name="Error (mm)")
    fig, ax = plt.subplots(figsize=(11, 5.2))
    sns.barplot(data=melted, x="Model", y="Error (mm)", hue="Metric", palette="viridis", ax=ax)
    ax.set_title("Chronological Test Benchmark: Baselines vs. Tweedie & Two-Stage Hurdle")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=18)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=8, padding=2)
    fig.tight_layout()
    path = out_dir / "02_model_benchmark_comparison.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _save_bucket_figure(results: list[dict[str, Any]], out_dir: Path) -> Path:
    """Plot MAE across the four rainfall intensity buckets per model."""
    rows = []
    for r in results:
        for bucket_name, b_stats in r["buckets"].items():
            if b_stats["mae"] is not None:
                rows.append({"Model": r["model"], "Bucket": bucket_name, "MAE (mm)": b_stats["mae"]})
    df_b = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    sns.barplot(data=df_b, x="Bucket", y="MAE (mm)", hue="Model", palette="mako", ax=ax)
    ax.set_title("Intensity-Bucketed Test MAE (Dry / Light / Moderate / Heavy)")
    ax.set_ylabel("MAE (mm)")
    fig.tight_layout()
    path = out_dir / "03_intensity_bucket_mae.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _save_actual_vs_predicted_figure(
    test_dates: pd.Series,
    y_test: np.ndarray,
    preds_map: dict[str, np.ndarray],
    best_model_name: str,
    out_dir: Path,
) -> Path:
    """Plot actual vs predicted scatter and a recent monsoon time-series window."""
    y_pred = preds_map[best_model_name]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    max_val = float(max(y_test.max(), y_pred.max(), 10.0))
    axes[0].scatter(y_test, y_pred, alpha=0.35, s=18, color="#028090", edgecolors="none")
    axes[0].plot([0, max_val], [0, max_val], "r--", linewidth=1.2, label="Perfect y = x")
    axes[0].set_title(f"Test Actual vs. Predicted ({best_model_name})")
    axes[0].set_xlabel("Actual Rainfall (mm)")
    axes[0].set_ylabel("Predicted Rainfall (mm)")
    axes[0].legend()

    # Show a 120-day slice containing the peak storm in test set
    peak_idx = int(np.argmax(y_test))
    start = max(0, peak_idx - 60)
    end = min(len(y_test), peak_idx + 60)
    axes[1].plot(test_dates.iloc[start:end], y_test[start:end], label="Actual (mm)", color="#1E2761", lw=1.6)
    axes[1].plot(
        test_dates.iloc[start:end],
        y_pred[start:end],
        label=f"{best_model_name} (mm)",
        color="#F96167",
        lw=1.4,
        alpha=0.9,
    )
    axes[1].set_title("Test Window Around Peak Storm Event")
    axes[1].set_ylabel("Rainfall (mm)")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend()

    fig.tight_layout()
    path = out_dir / "04_actual_vs_predicted.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _save_shap_and_pr_figures(
    lgbm_tweedie: TrainedModelBundle,
    hurdle_bundle: TrainedModelBundle,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Generate SHAP summary bar plot for LightGBM Tweedie and PR curve for Stage-1 Hurdle."""
    # SHAP summary on up to 500 chronological test samples
    X_proc = lgbm_tweedie.preprocessor.transform(X_test).iloc[:500]
    explainer = shap.TreeExplainer(lgbm_tweedie.model)
    shap_values = explainer.shap_values(X_proc)

    plt.figure(figsize=(10, 5.5))
    shap.summary_plot(shap_values, X_proc, plot_type="bar", max_display=15, show=False)
    plt.title("Top 15 Feature Attributions (LightGBM Tweedie SHAP)")
    plt.tight_layout()
    shap_path = out_dir / "05_shap_feature_importance.png"
    plt.savefig(shap_path, dpi=160)
    plt.close()

    # Stage-1 Precision-Recall curve
    y_bin = (y_test > 0.0).astype(int)
    p_rain = hurdle_bundle.model.predict_proba(X_test)
    precision, recall, _ = precision_recall_curve(y_bin, p_rain)
    pr_auc = average_precision_score(y_bin, p_rain)

    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    ax.plot(recall, precision, color="#028090", lw=2.0, label=f"Stage-1 Classifier (PR-AUC = {pr_auc:.3f})")
    ax.axhline(float(y_bin.mean()), color="gray", linestyle="--", label=f"Base Rain Rate = {y_bin.mean():.3f}")
    ax.set_title("Two-Stage Hurdle Stage-1 Rain Occurrence PR Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    fig.tight_layout()
    pr_path = out_dir / "06_hurdle_stage1_pr_curve.png"
    fig.savefig(pr_path, dpi=160)
    plt.close(fig)

    return shap_path, pr_path


def write_evaluation_artifacts(
    raw_df: pd.DataFrame,
    splits_meta: dict[str, Any],
    results: list[dict[str, Any]],
    preds_map: dict[str, np.ndarray],
    test_dates: pd.Series,
    y_test: np.ndarray,
    X_test: pd.DataFrame,
    lgbm_tweedie: TrainedModelBundle,
    hurdle_bundle: TrainedModelBundle,
) -> dict[str, Any]:
    """Generate evaluation plots, JSON metrics summary, and Markdown report."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Identify best primary model by lowest overall Test MAE among proposed/ML models
    best_entry = min(results, key=lambda r: r["test_mae_mm"])
    best_name = best_entry["model"]

    _save_eda_figure(raw_df, FIGURES_DIR)
    _save_benchmark_figure(results, FIGURES_DIR)
    _save_bucket_figure(results, FIGURES_DIR)
    _save_actual_vs_predicted_figure(test_dates, y_test, preds_map, best_name, FIGURES_DIR)
    _save_shap_and_pr_figures(lgbm_tweedie, hurdle_bundle, X_test, y_test, FIGURES_DIR)

    payload = {
        "station": STATION_NAME,
        "splits": splits_meta,
        "best_model_by_mae": best_name,
        "models": results,
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Render concise Markdown evaluation report
    lines = [
        f"# Rainfall Prediction (Exact mm) Evaluation Report — {STATION_NAME}",
        "",
        "## Chronological Split Summary",
        f"- **Train**: {splits_meta['train_start']} to {splits_meta['train_end']} ({splits_meta['train_rows']} rows)",
        f"- **Validation**: {splits_meta['val_start']} to {splits_meta['val_end']} ({splits_meta['val_rows']} rows)",
        f"- **Test**: {splits_meta['test_start']} to {splits_meta['test_end']} ({splits_meta['test_rows']} rows)",
        f"- **Test Dry-Day Rate (0 mm)**: {splits_meta['test_dry_pct']:.1f}%",
        "",
        "## Test Benchmark Summary",
        "| Model | Role | Test MAE (mm) | Test RMSE (mm) | Dry False Drizzle (>0.1mm) | Heavy (>50 mm) MAE |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in results:
        heavy_mae = r["buckets"]["Heavy (>50 mm)"]["mae"]
        heavy_str = f"{heavy_mae:.2f}" if heavy_mae is not None else "N/A"
        lines.append(
            f"| {r['model']} | {r['role']} | {r['test_mae_mm']:.3f} | {r['test_rmse_mm']:.3f} | "
            f"{r['dry_false_drizzle_rate'] * 100:.1f}% | {heavy_str} |"
        )

    lines.extend(
        [
            "",
            f"**Best Test MAE Model**: `{best_name}` ({best_entry['test_mae_mm']:.3f} mm, "
            f"95% CI [{best_entry['test_mae_ci95'][0]:.3f}, {best_entry['test_mae_ci95'][1]:.3f}])",
        ]
    )
    REPORT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")
    return payload
