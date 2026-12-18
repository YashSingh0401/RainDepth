"""Automated pipeline validation & sanity test suite (TC-01 through TC-05)."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import DATE_COL, METRICS_PATH, MODELS_DIR, RAW_DATA_PATH
from src.data_loader import load_or_fetch_weather_data, validate_raw_schema
from src.features import build_feature_dataframe, get_feature_columns
from src.preprocessing import chronological_split


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    if not RAW_DATA_PATH.exists():
        pytest.skip("Raw dataset not yet downloaded; run run_pipeline.py first.")
    return load_or_fetch_weather_data()


@pytest.fixture(scope="module")
def feat_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    return build_feature_dataframe(raw_df)


def test_tc01_schema_and_physical_bounds(raw_df: pd.DataFrame, feat_df: pd.DataFrame) -> None:
    """TC-01: Zero NaN targets, valid physical RH [0, 100], non-negative rainfall."""
    validate_raw_schema(raw_df)
    assert feat_df["target_rain_mm"].isna().sum() == 0
    assert (feat_df["target_rain_mm"] >= 0.0).all()
    rh = feat_df["relative_humidity_mean"].dropna()
    assert ((rh >= 0.0) & (rh <= 100.0)).all()


def test_tc02_no_temporal_leakage(raw_df: pd.DataFrame, feat_df: pd.DataFrame) -> None:
    """TC-02: Strict chronological ordering across Train/Val/Test + causal feature invariance."""
    splits = chronological_split(feat_df)
    assert splits.train_df[DATE_COL].max() < splits.val_df[DATE_COL].min()
    assert splits.val_df[DATE_COL].max() < splits.test_df[DATE_COL].min()

    # Future-mutation invariance: modifying future raw rows must NOT change past features
    cutoff_idx = 200
    mutated_raw = raw_df.copy()
    mutated_raw.loc[cutoff_idx + 10 :, "rain_mm"] = 999.0
    mutated_raw.loc[cutoff_idx + 10 :, "surface_pressure_mean"] = 950.0
    mutated_feat = build_feature_dataframe(mutated_raw)

    feature_cols = get_feature_columns(feat_df)
    # Rows strictly before cutoff_idx + 10 - 7 (accounting for 7-row warmup offset)
    check_rows = cutoff_idx - 10
    pd.testing.assert_frame_equal(
        feat_df.iloc[:check_rows][feature_cols].reset_index(drop=True),
        mutated_feat.iloc[:check_rows][feature_cols].reset_index(drop=True),
    )


def test_tc03_non_negative_predictions(feat_df: pd.DataFrame) -> None:
    """TC-03: All saved models output non-negative rainfall predictions (>= 0.0 mm) with no NaNs."""
    model_files = sorted(MODELS_DIR.glob("*.joblib"))
    model_files = [p for p in model_files if p.name != "feature_columns.joblib"]
    if not model_files:
        pytest.skip("Saved models not found; run run_pipeline.py first.")

    splits = chronological_split(feat_df)
    for model_path in model_files:
        bundle = joblib.load(model_path)
        preds = bundle.predict(splits.X_test)
        assert not np.isnan(preds).any(), f"NaN predictions in {model_path.name}"
        assert (preds >= 0.0).all(), f"Negative prediction in {model_path.name}"


def test_tc04_dry_day_calibration() -> None:
    """TC-04: Tweedie and Hurdle achieve lower dry-day false drizzle rate / dry MAE than Ridge MSE."""
    if not METRICS_PATH.exists():
        pytest.skip("Metrics summary not found; run run_pipeline.py first.")
    summary = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    by_name = {m["model"]: m for m in summary["models"]}

    ridge_dry_mae = by_name["Ridge Regression"]["dry_mae_mm"]
    ridge_drizzle = by_name["Ridge Regression"]["dry_false_drizzle_rate"]

    assert by_name["LightGBM Tweedie"]["dry_mae_mm"] < ridge_dry_mae
    assert by_name["Two-Stage Hurdle"]["dry_mae_mm"] < ridge_dry_mae
    assert (
        by_name["LightGBM Tweedie"]["dry_false_drizzle_rate"] < ridge_drizzle
        or by_name["Two-Stage Hurdle"]["dry_false_drizzle_rate"] < ridge_drizzle
    )


def test_tc05_storm_peaks_logged() -> None:
    """TC-05: Heavy rainfall (>50 mm) RMSE and bias are finite and logged for all models."""
    if not METRICS_PATH.exists():
        pytest.skip("Metrics summary not found; run run_pipeline.py first.")
    summary = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    for m in summary["models"]:
        heavy = m["buckets"]["Heavy (>50 mm)"]
        if heavy["count"] > 0:
            assert np.isfinite(heavy["mae"])
            assert np.isfinite(heavy["rmse"])
            assert np.isfinite(heavy["bias"])
