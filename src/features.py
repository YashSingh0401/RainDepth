"""Causal meteorological feature engineering for next-day rainfall (mm) forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATE_COL, TARGET_COL


def _compute_days_since_rain(rain_series: pd.Series, wet_threshold: float = 0.1) -> pd.Series:
    """Compute causal consecutive dry days up to and including day t."""
    counts = np.zeros(len(rain_series), dtype=np.float64)
    streak = 0
    for idx, val in enumerate(rain_series.to_numpy(dtype=np.float64)):
        if np.isnan(val) or val <= wet_threshold:
            streak += 1
        else:
            streak = 0
        counts[idx] = float(streak)
    return pd.Series(counts, index=rain_series.index)


def build_feature_dataframe(
    raw_df: pd.DataFrame,
    include_unlabeled_tail: bool = False,
) -> pd.DataFrame:
    """Create strictly causal features at day t to predict day t+1 rainfall (mm).

    Returns a DataFrame containing DATE_COL, target_date, all engineered features,
    and TARGET_COL, sorted chronologically with warmup rows removed. When
    include_unlabeled_tail=False (training/eval), rows without a known next-day
    target are dropped; when True (live inference), the latest row is retained.
    """
    df = raw_df.sort_values(DATE_COL).reset_index(drop=True).copy()

    # Target: next-day rainfall depth in mm (strictly t+1)
    df[TARGET_COL] = df["rain_mm"].shift(-1)
    df["target_date"] = df[DATE_COL] + pd.Timedelta(days=1)

    # Cyclical calendar features for the target date (deterministic, zero leakage)
    target_doy = df["target_date"].dt.day_of_year.astype(float)
    target_month = df["target_date"].dt.month.astype(float)
    df["sin_doy"] = np.sin(2.0 * np.pi * target_doy / 365.25)
    df["cos_doy"] = np.cos(2.0 * np.pi * target_doy / 365.25)
    df["sin_month"] = np.sin(2.0 * np.pi * target_month / 12.0)
    df["cos_month"] = np.cos(2.0 * np.pi * target_month / 12.0)

    # Physical atmospheric derived variables observed up to day t
    df["dew_point_spread"] = df["temp_mean"] - df["dew_point_mean"]
    df["temp_range"] = df["temp_max"] - df["temp_min"]
    wind_rad = np.deg2rad(df["wind_direction_dominant"])
    df["wind_u"] = df["wind_speed_max"] * np.cos(wind_rad)
    df["wind_v"] = df["wind_speed_max"] * np.sin(wind_rad)
    df["gust_ratio"] = df["wind_gusts_max"] / np.maximum(df["wind_speed_max"], 1.0)
    df["humidity_pressure_ratio"] = df["relative_humidity_mean"] / np.maximum(
        df["surface_pressure_mean"], 1.0
    )

    # Synoptic pressure & humidity tendency deltas
    df["pressure_delta_1d"] = df["surface_pressure_mean"] - df["surface_pressure_mean"].shift(1)
    df["pressure_delta_3d"] = df["surface_pressure_mean"] - df["surface_pressure_mean"].shift(3)
    df["humidity_delta_1d"] = df["relative_humidity_mean"] - df["relative_humidity_mean"].shift(1)
    df["temp_delta_1d"] = df["temp_mean"] - df["temp_mean"].shift(1)

    # Meteorological lags relative to target day t+1 (lag1 = day t, lag2 = day t-1, etc.)
    lag_specs = {
        "rain": ("rain_mm", [1, 2, 3, 5, 7]),
        "rh": ("relative_humidity_mean", [1, 2, 3, 7]),
        "pressure": ("surface_pressure_mean", [1, 2, 3, 7]),
        "cloud": ("cloud_cover_mean", [1, 2, 3]),
        "temp": ("temp_mean", [1, 2, 3]),
        "wind": ("wind_speed_max", [1, 2, 3]),
    }
    for prefix, (src_col, lags) in lag_specs.items():
        for lag in lags:
            # shift(lag - 1) because row t already holds day t (lag 1 relative to t+1)
            df[f"{prefix}_lag{lag}"] = df[src_col].shift(lag - 1)

    # Causal rolling aggregations over recent windows ending at day t
    for win in (3, 7, 14):
        df[f"rain_roll{win}_sum"] = df["rain_mm"].rolling(win, min_periods=1).sum()
        df[f"rain_roll{win}_mean"] = df["rain_mm"].rolling(win, min_periods=1).mean()
    df["rain_roll7_max"] = df["rain_mm"].rolling(7, min_periods=1).max()
    df["rain_roll7_wet_days"] = (df["rain_mm"] > 0.1).astype(float).rolling(7, min_periods=1).sum()
    df["rain_roll14_wet_days"] = (df["rain_mm"] > 0.1).astype(float).rolling(14, min_periods=1).sum()

    for win in (3, 7):
        df[f"rh_roll{win}_mean"] = df["relative_humidity_mean"].rolling(win, min_periods=1).mean()
        df[f"pressure_roll{win}_mean"] = df["surface_pressure_mean"].rolling(win, min_periods=1).mean()
        df[f"cloud_roll{win}_mean"] = df["cloud_cover_mean"].rolling(win, min_periods=1).mean()

    df["days_since_rain"] = _compute_days_since_rain(df["rain_mm"])

    # Drop raw wind_direction_dominant (replaced by cyclical wind_u/wind_v) and rain_mm (captured as rain_lag1)
    # Keep DATE_COL and target_date for chronological splitting and audit checks.
    df = df.drop(columns=["wind_direction_dominant", "rain_mm"])

    # Drop initial 7-day lag warmup rows (and final unlabeled row unless predicting live)
    df = df.iloc[7:]
    if not include_unlabeled_tail:
        df = df.dropna(subset=[TARGET_COL])
    df = df.reset_index(drop=True)
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return ordered list of numeric predictor columns excluding metadata and target."""
    excluded = {DATE_COL, "target_date", TARGET_COL}
    return [col for col in df.columns if col not in excluded]
