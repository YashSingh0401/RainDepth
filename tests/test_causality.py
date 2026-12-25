"""Unit tests verifying chronological and causal integrity of feature engineering."""

import numpy as np
import pandas as pd

from src.config import DATE_COL, TARGET_COL
from src.features import build_feature_dataframe


def _make_synthetic_raw(n_days: int = 30) -> pd.DataFrame:
    dates = pd.date_range(start="2020-01-01", periods=n_days, freq="D")
    return pd.DataFrame(
        {
            DATE_COL: dates,
            "temp_max": 30.0,
            "temp_min": 20.0,
            "temp_mean": 25.0,
            "dew_point_mean": 15.0,
            "relative_humidity_mean": 60.0,
            "surface_pressure_mean": 1013.0,
            "wind_speed_max": 10.0,
            "wind_gusts_max": 15.0,
            "wind_direction_dominant": 180.0,
            "cloud_cover_mean": 20.0,
            "shortwave_radiation_sum": 18.5,
            "evapotranspiration": 4.2,
            "rain_mm": np.arange(n_days, dtype=float),
        }
    )


def test_feature_causality_and_target_alignment() -> None:
    """Verify that target_rain_mm at row t is strictly rain_mm at day t+1."""
    raw_df = _make_synthetic_raw(30)
    feat_df = build_feature_dataframe(raw_df)

    for _, row in feat_df.iterrows():
        t_date = row[DATE_COL]
        raw_idx = raw_df.index[raw_df[DATE_COL] == t_date][0]
        assert row[TARGET_COL] == raw_df.loc[raw_idx + 1, "rain_mm"]


def test_no_future_leakage_in_lags() -> None:
    """Verify that rain_lag1 corresponds to day t (current day's rain)."""
    raw_df = _make_synthetic_raw(20)
    feat_df = build_feature_dataframe(raw_df)

    for _, row in feat_df.iterrows():
        t_date = row[DATE_COL]
        expected_rain = raw_df.loc[raw_df[DATE_COL] == t_date, "rain_mm"].iloc[0]
        assert row["rain_lag1"] == expected_rain
