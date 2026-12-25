"""FastAPI serving layer for RainDepth next-day rainfall (mm) predictions."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import List

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import DATE_COL, MODELS_DIR
from src.pipeline import RainDepthInferencePipeline
from src.schemas import validate_raw_data

PIPELINE: RainDepthInferencePipeline | None = None


def _load_serving_pipeline() -> RainDepthInferencePipeline | None:
    """Load unified Two-Stage Hurdle pipeline, falling back to bundle + feature schema."""
    pipeline_path = MODELS_DIR / "two_stage_hurdle_pipeline.joblib"
    if pipeline_path.exists():
        return RainDepthInferencePipeline.load(pipeline_path)

    bundle_path = MODELS_DIR / "two_stage_hurdle.joblib"
    cols_path = MODELS_DIR / "feature_columns.joblib"
    if bundle_path.exists() and cols_path.exists():
        bundle = joblib.load(bundle_path)
        feat_cols = joblib.load(cols_path)
        return RainDepthInferencePipeline(bundle, feat_cols)
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load serialized model pipeline on application startup."""
    global PIPELINE
    PIPELINE = _load_serving_pipeline()
    yield


app = FastAPI(
    title="RainDepth API",
    description="Production API for next-day exact rainfall depth (mm) forecasting.",
    version="1.0.0",
    lifespan=lifespan,
)


class WeatherRecord(BaseModel):
    """Schema for a single day's Open-Meteo weather observation."""

    date: str = Field(..., description="Date in YYYY-MM-DD format")
    temp_max: float = Field(..., ge=-50, le=60)
    temp_min: float = Field(..., ge=-50, le=60)
    temp_mean: float = Field(..., ge=-50, le=60)
    dew_point_mean: float = Field(..., ge=-50, le=60)
    relative_humidity_mean: float = Field(..., ge=0, le=100)
    surface_pressure_mean: float = Field(..., ge=800, le=1100)
    wind_speed_max: float = Field(..., ge=0)
    wind_gusts_max: float = Field(..., ge=0)
    wind_direction_dominant: float = Field(..., ge=0, le=360)
    cloud_cover_mean: float = Field(..., ge=0, le=100)
    shortwave_radiation_sum: float = Field(..., ge=0)
    evapotranspiration: float = Field(..., ge=0)
    rain_mm: float = Field(..., ge=0)


class PredictionRequest(BaseModel):
    """Batch of sequential weather observations required for 7-14d causal features."""

    observations: List[WeatherRecord]


class PredictionResponse(BaseModel):
    """Prediction response for a target forecast date."""

    target_date: str
    predicted_rain_mm: float
    rain_probability: float | None = None


@app.get("/health")
def health_check() -> dict[str, object]:
    """Service health check."""
    return {"status": "healthy", "model_loaded": PIPELINE is not None}


@app.post("/predict", response_model=List[PredictionResponse])
def predict(request: PredictionRequest) -> List[PredictionResponse]:
    """Predict next-day rainfall depth (mm). Requires >= 14 historical days."""
    if PIPELINE is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if len(request.observations) < 14:
        raise HTTPException(
            status_code=400,
            detail="At least 14 days of historical observations are required for feature engineering.",
        )

    df = pd.DataFrame([obs.model_dump() for obs in request.observations])
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df = validate_raw_data(df)

    try:
        results = PIPELINE.predict(df)
        if results.empty:
            raise HTTPException(status_code=400, detail="Insufficient data after feature engineering.")

        return [
            PredictionResponse(
                target_date=str(row["target_date"].date()),
                predicted_rain_mm=round(float(row["predicted_rain_mm"]), 4),
                rain_probability=(
                    round(float(row["rain_probability"]), 4)
                    if "rain_probability" in row and pd.notna(row["rain_probability"])
                    else None
                ),
            )
            for _, row in results.iterrows()
        ]
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}") from exc


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
