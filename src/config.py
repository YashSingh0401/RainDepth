"""Project configuration constants, paths, and schema definitions."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_DATA_PATH = DATA_DIR / "bhopal_weather_raw.csv"
PROCESSED_DATA_PATH = DATA_DIR / "bhopal_weather_features.csv"
METRICS_PATH = REPORTS_DIR / "metrics_summary.json"
REPORT_MD_PATH = REPORTS_DIR / "evaluation_report.md"

# Bhopal, India (aligned with TIT Bhopal context)
STATION_NAME = "Bhopal, India"
STATION_LAT = 23.2599
STATION_LON = 77.4126
STATION_TIMEZONE = "Asia/Kolkata"
DEFAULT_START_DATE = "2010-01-01"
DEFAULT_END_DATE = "2025-12-31"

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

OPEN_METEO_DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "dew_point_2m_mean",
    "relative_humidity_2m_mean",
    "surface_pressure_mean",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
    "cloud_cover_mean",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
    "precipitation_sum",
]

COLUMN_RENAME_MAP = {
    "time": "date",
    "temperature_2m_max": "temp_max",
    "temperature_2m_min": "temp_min",
    "temperature_2m_mean": "temp_mean",
    "dew_point_2m_mean": "dew_point_mean",
    "relative_humidity_2m_mean": "relative_humidity_mean",
    "surface_pressure_mean": "surface_pressure_mean",
    "wind_speed_10m_max": "wind_speed_max",
    "wind_gusts_10m_max": "wind_gusts_max",
    "wind_direction_10m_dominant": "wind_direction_dominant",
    "cloud_cover_mean": "cloud_cover_mean",
    "shortwave_radiation_sum": "shortwave_radiation_sum",
    "et0_fao_evapotranspiration": "evapotranspiration",
    "precipitation_sum": "rain_mm",
}

TARGET_COL = "target_rain_mm"
DATE_COL = "date"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42

# Rainfall intensity evaluation buckets (mm)
RAINFALL_BUCKETS = [
    ("Dry (0 mm)", 0.0, 0.0, True),
    ("Light (0.1-10 mm)", 0.0, 10.0, False),
    ("Moderate (10-50 mm)", 10.0, 50.0, False),
    ("Heavy (>50 mm)", 50.0, float("inf"), False),
]
