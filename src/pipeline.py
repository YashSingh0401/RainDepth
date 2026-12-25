"""Unified inference pipeline wrapping feature engineering and model bundles."""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Any
import joblib
from pathlib import Path

from src.features import build_feature_dataframe
from src.models import TrainedModelBundle
from src.config import TARGET_COL

class RainDepthInferencePipeline:
    """
    Unified pipeline that takes raw weather data, engineers features,
    and produces predictions using a specific model bundle.
    """

    def __init__(self, model_bundle: TrainedModelBundle, feature_columns: list[str]):
        self.model_bundle = model_bundle
        self.feature_columns = feature_columns

    def predict(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """
        Produces predictions for a raw input dataframe.
        The input must contain the required meteorological columns for feature engineering.
        """
        # Ensure DATE_COL exists for sorting
        df = raw_df.copy()
        if 'date' not in df.columns and 'time' in df.columns:
            df = df.rename(columns={'time': 'date'})

        # 1. Feature Engineering (include latest unlabeled day for live forecasting)
        feat_df = build_feature_dataframe(df, include_unlabeled_tail=True)

        if feat_df.empty:
            return pd.DataFrame()

        # 2. Extract predictor features
        X = feat_df[self.feature_columns]

        # 3. Model Prediction
        preds = self.model_bundle.predict(X)

        # 4. Prepare Output
        results = feat_df[['target_date']].copy()
        results['predicted_rain_mm'] = preds

        # If the bundle is a Hurdle model, we can also extract probabilities
        if hasattr(self.model_bundle.model, 'predict_proba'):
            results['rain_probability'] = self.model_bundle.model.predict_proba(X)

        return results

    def save(self, path: str | Path):
        """Serialize the entire pipeline."""
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "RainDepthInferencePipeline":
        """Load a serialized pipeline."""
        return joblib.load(path)
