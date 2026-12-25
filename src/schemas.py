"""Data validation schemas for RainDepth using Pandera."""

from __future__ import annotations

import pandas as pd
try:
    import pandera.pandas as pa
except ImportError:  # pragma: no cover - fallback for older pandera versions
    import pandera as pa

from src.config import DATE_COL

# Schema for raw weather data (Open-Meteo daily archive format)
RawWeatherSchema = pa.DataFrameSchema(
    columns={
        DATE_COL: pa.Column(pa.DateTime),
        "temp_max": pa.Column(pa.Float, pa.Check.between(-50, 60)),
        "temp_min": pa.Column(pa.Float, pa.Check.between(-50, 60)),
        "temp_mean": pa.Column(pa.Float, pa.Check.between(-50, 60)),
        "dew_point_mean": pa.Column(pa.Float, pa.Check.between(-50, 60)),
        "relative_humidity_mean": pa.Column(pa.Float, pa.Check.between(0, 100)),
        "surface_pressure_mean": pa.Column(pa.Float, pa.Check.between(800, 1100)),
        "wind_speed_max": pa.Column(pa.Float, pa.Check.ge(0)),
        "wind_gusts_max": pa.Column(pa.Float, pa.Check.ge(0)),
        "wind_direction_dominant": pa.Column(pa.Float, pa.Check.between(0, 360)),
        "cloud_cover_mean": pa.Column(pa.Float, pa.Check.between(0, 100)),
        "shortwave_radiation_sum": pa.Column(pa.Float, pa.Check.ge(0)),
        "evapotranspiration": pa.Column(pa.Float, pa.Check.ge(0)),
        "rain_mm": pa.Column(pa.Float, pa.Check.ge(0)),
    },
    index=None,
    coerce=True,
    strict=False,
)


def validate_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and coerce raw weather DataFrame against RawWeatherSchema."""
    return RawWeatherSchema.validate(df)
