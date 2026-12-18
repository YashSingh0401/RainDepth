"""Chronological data splitting and train-only preprocessing pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DATE_COL, TARGET_COL, TRAIN_RATIO, VAL_RATIO
from src.features import get_feature_columns


@dataclass
class ChronologicalSplits:
    """Container for strictly chronological Train / Validation / Test splits."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    feature_cols: list[str]

    @property
    def X_train(self) -> pd.DataFrame:
        return self.train_df[self.feature_cols]

    @property
    def y_train(self) -> np.ndarray:
        return self.train_df[TARGET_COL].to_numpy(dtype=np.float64)

    @property
    def X_val(self) -> pd.DataFrame:
        return self.val_df[self.feature_cols]

    @property
    def y_val(self) -> np.ndarray:
        return self.val_df[TARGET_COL].to_numpy(dtype=np.float64)

    @property
    def X_test(self) -> pd.DataFrame:
        return self.test_df[self.feature_cols]

    @property
    def y_test(self) -> np.ndarray:
        return self.test_df[TARGET_COL].to_numpy(dtype=np.float64)


class MissingnessIndicatorImputer(BaseEstimator, TransformerMixin):
    """Appends binary missing-value indicator flags and applies train-fitted median imputation."""

    def __init__(self) -> None:
        self.imputer = SimpleImputer(strategy="median")
        self.indicator_cols_: list[str] = []
        self.feature_names_in_: list[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> "MissingnessIndicatorImputer":
        X_df = pd.DataFrame(X).copy()
        self.feature_names_in_ = list(X_df.columns)
        self.indicator_cols_ = [col for col in self.feature_names_in_ if X_df[col].isna().any()]
        self.imputer.fit(X_df[self.feature_names_in_])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_df = pd.DataFrame(X)[self.feature_names_in_].copy()
        imputed = pd.DataFrame(
            self.imputer.transform(X_df),
            columns=self.feature_names_in_,
            index=X_df.index,
        )
        for col in self.indicator_cols_:
            imputed[f"{col}_isna"] = X_df[col].isna().astype(np.float64)
        return imputed

    def get_feature_names_out(self) -> list[str]:
        return self.feature_names_in_ + [f"{col}_isna" for col in self.indicator_cols_]


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
) -> ChronologicalSplits:
    """Split DataFrame sequentially into Train / Validation / Test without shuffling (TC-02)."""
    sorted_df = df.sort_values(DATE_COL).reset_index(drop=True)
    n = len(sorted_df)
    if n < 30:
        raise ValueError(f"Dataset too small ({n} rows) for chronological split.")

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = sorted_df.iloc[:train_end].reset_index(drop=True)
    val_df = sorted_df.iloc[train_end:val_end].reset_index(drop=True)
    test_df = sorted_df.iloc[val_end:].reset_index(drop=True)

    # Assert strict chronological ordering across split boundaries
    assert train_df[DATE_COL].max() < val_df[DATE_COL].min()
    assert val_df[DATE_COL].max() < test_df[DATE_COL].min()

    feature_cols = get_feature_columns(sorted_df)
    return ChronologicalSplits(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        feature_cols=feature_cols,
    )


def build_tree_preprocessor() -> MissingnessIndicatorImputer:
    """Create train-only imputer + missingness flagger for tree/GBDT models."""
    return MissingnessIndicatorImputer()


def build_linear_preprocessor() -> Pipeline:
    """Create train-only imputer + StandardScaler pipeline for linear baselines."""
    return Pipeline(
        steps=[
            ("imputer", MissingnessIndicatorImputer()),
            ("scaler", StandardScaler()),
        ]
    )
