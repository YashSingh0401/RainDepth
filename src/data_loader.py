"""Historical daily meteorological data ingestion and schema validation."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from src.config import (
    COLUMN_RENAME_MAP,
    DATA_DIR,
    DATE_COL,
    DEFAULT_END_DATE,
    DEFAULT_START_DATE,
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_DAILY_VARS,
    RAW_DATA_PATH,
    STATION_LAT,
    STATION_LON,
    STATION_TIMEZONE,
)


def fetch_open_meteo_daily(
    latitude: float = STATION_LAT,
    longitude: float = STATION_LON,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    timezone: str = STATION_TIMEZONE,
    timeout: int = 60,
) -> pd.DataFrame:
    """Fetch daily historical weather logs from the Open-Meteo Archive API."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(OPEN_METEO_DAILY_VARS),
        "timezone": timezone,
    }
    response = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=timeout)
    response.raise_for_status()
    payload = response.json()

    if "daily" not in payload:
        raise ValueError(f"Unexpected Open-Meteo response keys: {list(payload.keys())}")

    df = pd.DataFrame(payload["daily"])
    df = df.rename(columns=COLUMN_RENAME_MAP)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df = df.sort_values(DATE_COL).drop_duplicates(subset=[DATE_COL]).reset_index(drop=True)
    return df


def validate_raw_schema(df: pd.DataFrame) -> None:
    """Validate physical ranges, date monotonicity, and required columns (TC-01)."""
    required_cols = set(COLUMN_RENAME_MAP.values())
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns in raw data: {sorted(missing_cols)}")

    if not df[DATE_COL].is_monotonic_increasing:
        raise ValueError("Date column must be strictly sorted in chronological order.")

    if df["rain_mm"].isna().any():
        raise ValueError(f"Found {int(df['rain_mm'].isna().sum())} NaN values in rain_mm.")

    if (df["rain_mm"] < 0).any():
        raise ValueError("Found negative rainfall values in raw rain_mm.")

    rh = df["relative_humidity_mean"].dropna()
    if ((rh < 0) | (rh > 100)).any():
        raise ValueError("relative_humidity_mean out of physical bounds [0, 100].")


def load_or_fetch_weather_data(
    csv_path: Optional[Path] = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load cached raw weather CSV if present, otherwise download from Open-Meteo."""
    target_path = Path(csv_path) if csv_path is not None else RAW_DATA_PATH
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if target_path.exists() and not force_refresh:
        df = pd.read_csv(target_path, parse_dates=[DATE_COL])
        df = df.sort_values(DATE_COL).reset_index(drop=True)
    else:
        df = fetch_open_meteo_daily()
        df.to_csv(target_path, index=False)

    validate_raw_schema(df)
    return df
