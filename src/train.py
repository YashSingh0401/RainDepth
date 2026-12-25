"""End-to-end training orchestrator saving models and evaluation outputs."""

from __future__ import annotations

from typing import Any

import joblib

from src.config import DATE_COL, MODELS_DIR, PROCESSED_DATA_PATH
from src.data_loader import load_or_fetch_weather_data
from src.evaluate import evaluate_bundle, write_evaluation_artifacts
from src.features import build_feature_dataframe
from src.models import (
    MeanBaseline,
    PersistenceBaseline,
    TrainedModelBundle,
    train_lightgbm_quantile,
    train_lightgbm_tweedie,
    train_random_forest_baseline,
    train_ridge_baseline,
    train_two_stage_hurdle,
    train_xgboost_tweedie,
)
from src.pipeline import RainDepthInferencePipeline
from src.preprocessing import chronological_split


def run_training_pipeline(force_refresh_data: bool = False) -> dict[str, Any]:
    """Execute ingestion, feature engineering, chronological split, training, and evaluation."""
    raw_df = load_or_fetch_weather_data(force_refresh=force_refresh_data)
    feat_df = build_feature_dataframe(raw_df)
    feat_df.to_csv(PROCESSED_DATA_PATH, index=False)

    splits = chronological_split(feat_df)
    X_train, y_train = splits.X_train, splits.y_train
    X_val, y_val = splits.X_val, splits.y_val
    X_test, y_test = splits.X_test, splits.y_test

    splits_meta = {
        "train_start": str(splits.train_df[DATE_COL].min().date()),
        "train_end": str(splits.train_df[DATE_COL].max().date()),
        "train_rows": int(len(splits.train_df)),
        "val_start": str(splits.val_df[DATE_COL].min().date()),
        "val_end": str(splits.val_df[DATE_COL].max().date()),
        "val_rows": int(len(splits.val_df)),
        "test_start": str(splits.test_df[DATE_COL].min().date()),
        "test_end": str(splits.test_df[DATE_COL].max().date()),
        "test_rows": int(len(splits.test_df)),
        "test_dry_pct": float((y_test == 0.0).mean() * 100.0),
        "n_features": int(len(splits.feature_cols)),
    }

    # Train baselines and proposed models
    persistence_model = PersistenceBaseline().fit(X_train, y_train)
    mean_model = MeanBaseline().fit(X_train, y_train)

    bundles: list[TrainedModelBundle] = [
        TrainedModelBundle(name="Persistence", role="Naive Baseline", model=persistence_model),
        TrainedModelBundle(name="Training Mean", role="Climatology Baseline", model=mean_model),
        train_ridge_baseline(X_train, y_train, X_val, y_val),
        train_random_forest_baseline(X_train, y_train, X_val, y_val),
        train_lightgbm_tweedie(X_train, y_train, X_val, y_val),
        train_xgboost_tweedie(X_train, y_train, X_val, y_val),
        train_two_stage_hurdle(X_train, y_train, X_val, y_val),
        train_lightgbm_quantile(X_train, y_train, X_val, y_val, quantile=0.10),
        train_lightgbm_quantile(X_train, y_train, X_val, y_val, quantile=0.90),
    ]

    # Save fitted models & feature schema via Joblib
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    slug_map = {
        "Persistence": "persistence_baseline.joblib",
        "Training Mean": "mean_baseline.joblib",
        "Ridge Regression": "ridge_baseline.joblib",
        "Random Forest": "random_forest_baseline.joblib",
        "LightGBM Tweedie": "lightgbm_tweedie.joblib",
        "XGBoost Tweedie": "xgboost_tweedie.joblib",
        "Two-Stage Hurdle": "two_stage_hurdle.joblib",
        "LightGBM Quantile 10": "lightgbm_quantile_10.joblib",
        "LightGBM Quantile 90": "lightgbm_quantile_90.joblib",
    }
    for bundle in bundles:
        joblib.dump(bundle, MODELS_DIR / slug_map[bundle.name])
    joblib.dump(splits.feature_cols, MODELS_DIR / "feature_columns.joblib")

    # Save Unified Inference Pipeline for the best model (Hurdle)
    hurdle_bundle = next(b for b in bundles if b.name == "Two-Stage Hurdle")
    inference_pipeline = RainDepthInferencePipeline(hurdle_bundle, splits.feature_cols)
    inference_pipeline.save(MODELS_DIR / "two_stage_hurdle_pipeline.joblib")

    results = []
    preds_map = {}
    for bundle in bundles:
        metrics, y_pred = evaluate_bundle(bundle, X_test, y_test)
        results.append(metrics)
        preds_map[bundle.name] = y_pred

    lgbm_tweedie = next(b for b in bundles if b.name == "LightGBM Tweedie")
    hurdle_bundle = next(b for b in bundles if b.name == "Two-Stage Hurdle")

    summary = write_evaluation_artifacts(
        raw_df=raw_df,
        splits_meta=splits_meta,
        results=results,
        preds_map=preds_map,
        test_dates=splits.test_df["target_date"],
        y_test=y_test,
        X_test=X_test,
        lgbm_tweedie=lgbm_tweedie,
        hurdle_bundle=hurdle_bundle,
    )
    return summary
