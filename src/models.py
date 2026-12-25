"""Baseline, Tweedie GBDT, and Two-Stage Hurdle rainfall prediction models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error
from xgboost import XGBRegressor

from src.config import RANDOM_SEED
from src.preprocessing import build_linear_preprocessor, build_tree_preprocessor


class PersistenceBaseline(BaseEstimator, RegressorMixin):
    """Naive persistence baseline predicting next-day rainfall equals today's rainfall."""

    def __init__(self, lag_col: str = "rain_lag1") -> None:
        self.lag_col = lag_col

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "PersistenceBaseline":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        vals = X[self.lag_col].fillna(0.0).to_numpy(dtype=np.float64)
        return np.clip(vals, 0.0, None)


class MeanBaseline(BaseEstimator, RegressorMixin):
    """Naive climatology baseline predicting constant training-set mean rainfall."""

    def __init__(self) -> None:
        self.mean_rain_: float = 0.0

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "MeanBaseline":
        self.mean_rain_ = float(np.clip(np.mean(y), 0.0, None))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.mean_rain_, dtype=np.float64)


class TwoStageHurdleRegressor(BaseEstimator, RegressorMixin):
    """Two-Stage Hurdle model: Stage-1 rain classifier + Stage-2 log1p intensity regressor."""

    def __init__(
        self,
        rain_threshold_mm: float = 0.0,
        prob_cutoff: float = 0.25,
        smearing_factor: float = 1.0,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.rain_threshold_mm = rain_threshold_mm
        self.prob_cutoff = prob_cutoff
        self.smearing_factor = smearing_factor
        self.random_state = random_state
        self.preprocessor_ = build_tree_preprocessor()
        self.classifier_: lgb.LGBMClassifier | None = None
        self.regressor_: lgb.LGBMRegressor | None = None
        self.best_cutoff_: float = prob_cutoff
        self.best_smearing_: float = 1.0

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
    ) -> "TwoStageHurdleRegressor":
        X_tr_proc = self.preprocessor_.fit_transform(X_train)
        y_tr_bin = (y_train > self.rain_threshold_mm).astype(int)

        clf = lgb.LGBMClassifier(
            objective="binary",
            learning_rate=0.03,
            n_estimators=1200,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )

        if X_val is not None and y_val is not None:
            X_va_proc = self.preprocessor_.transform(X_val)
            y_va_bin = (y_val > self.rain_threshold_mm).astype(int)
            clf.fit(
                X_tr_proc,
                y_tr_bin,
                eval_set=[(X_va_proc, y_va_bin)],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
        else:
            X_va_proc = None
            clf.fit(X_tr_proc, y_tr_bin)
        self.classifier_ = clf

        # Stage 2: train strictly on rainy rows in log1p space
        rainy_tr = y_train > self.rain_threshold_mm
        X_tr_rain = X_tr_proc.loc[rainy_tr]
        y_tr_log = np.log1p(y_train[rainy_tr])

        reg = lgb.LGBMRegressor(
            objective="regression",
            learning_rate=0.03,
            n_estimators=1200,
            num_leaves=31,
            min_child_samples=15,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )

        if X_va_proc is not None and y_val is not None and (y_val > self.rain_threshold_mm).any():
            rainy_va = y_val > self.rain_threshold_mm
            reg.fit(
                X_tr_rain,
                y_tr_log,
                eval_set=[(X_va_proc.loc[rainy_va], np.log1p(y_val[rainy_va]))],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
        else:
            reg.fit(X_tr_rain, y_tr_log)
        self.regressor_ = reg

        # Estimate Duan smearing factor on training rainy residuals (capped for stability)
        tr_log_pred = reg.predict(X_tr_rain)
        smear = float(np.clip(np.mean(np.exp(y_tr_log - tr_log_pred)), 1.0, 1.5))

        # Tune probability cutoff and smearing usage on validation set if provided
        if X_va_proc is not None and y_val is not None:
            p_va = clf.predict_proba(X_va_proc)[:, 1]
            mm_va_raw = np.clip(np.expm1(reg.predict(X_va_proc)), 0.0, None)
            best_mae = float("inf")
            best_cfg = (self.prob_cutoff, 1.0)
            for s_factor in (1.0, smear):
                for cutoff in (0.0, 0.15, 0.25, 0.35, 0.45, 0.55):
                    gate = (p_va >= cutoff).astype(np.float64)
                    preds = np.clip(gate * p_va * mm_va_raw * s_factor, 0.0, None)
                    mae = mean_absolute_error(y_val, preds)
                    if mae < best_mae:
                        best_mae = mae
                        best_cfg = (cutoff, s_factor)
            self.best_cutoff_, self.best_smearing_ = best_cfg
        else:
            self.best_cutoff_ = self.prob_cutoff
            self.best_smearing_ = self.smearing_factor

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.classifier_ is None:
            raise RuntimeError("Model has not been fitted.")
        X_proc = self.preprocessor_.transform(X)
        return self.classifier_.predict_proba(X_proc)[:, 1]

    def predict_conditional_mm(self, X: pd.DataFrame) -> np.ndarray:
        if self.regressor_ is None:
            raise RuntimeError("Model has not been fitted.")
        X_proc = self.preprocessor_.transform(X)
        mm_raw = np.expm1(self.regressor_.predict(X_proc))
        return np.clip(mm_raw * self.best_smearing_, 0.0, None)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p_rain = self.predict_proba(X)
        mm_cond = self.predict_conditional_mm(X)
        gate = (p_rain >= self.best_cutoff_).astype(np.float64)
        return np.clip(gate * p_rain * mm_cond, 0.0, None)


@dataclass
class TrainedModelBundle:
    """Wrapper holding a fitted model, its preprocessor (if separate), and metadata."""

    name: str
    role: str
    model: Any
    preprocessor: Any = None
    params: dict[str, Any] = field(default_factory=dict)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.preprocessor is not None:
            X_proc = self.preprocessor.transform(X)
            preds = self.model.predict(X_proc)
        else:
            preds = self.model.predict(X)
        return np.clip(np.asarray(preds, dtype=np.float64), 0.0, None)


def train_ridge_baseline(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> TrainedModelBundle:
    """Train Ridge regression baseline with alpha tuned on validation MAE."""
    pre = build_linear_preprocessor()
    X_tr = pre.fit_transform(X_train)
    X_va = pre.transform(X_val)

    best_alpha = 10.0
    best_mae = float("inf")
    best_model = None
    for alpha in (0.1, 1.0, 10.0, 50.0, 100.0, 500.0):
        candidate = Ridge(alpha=alpha, random_state=RANDOM_SEED)
        candidate.fit(X_tr, y_train)
        preds = np.clip(candidate.predict(X_va), 0.0, None)
        mae = mean_absolute_error(y_val, preds)
        if mae < best_mae:
            best_mae = mae
            best_alpha = alpha
            best_model = candidate

    return TrainedModelBundle(
        name="Ridge Regression",
        role="Linear Baseline",
        model=best_model,
        preprocessor=pre,
        params={"alpha": best_alpha, "val_mae": float(best_mae)},
    )


def train_random_forest_baseline(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> TrainedModelBundle:
    """Train Random Forest bagging ensemble baseline."""
    pre = build_tree_preprocessor()
    X_tr = pre.fit_transform(X_train)
    X_va = pre.transform(X_val)

    best_depth = 14
    best_mae = float("inf")
    best_model = None
    for max_depth in (10, 14, 20):
        candidate = RandomForestRegressor(
            n_estimators=250,
            max_depth=max_depth,
            min_samples_leaf=5,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        candidate.fit(X_tr, y_train)
        preds = np.clip(candidate.predict(X_va), 0.0, None)
        mae = mean_absolute_error(y_val, preds)
        if mae < best_mae:
            best_mae = mae
            best_depth = max_depth
            best_model = candidate

    return TrainedModelBundle(
        name="Random Forest",
        role="Bagging Ensemble",
        model=best_model,
        preprocessor=pre,
        params={"max_depth": best_depth, "n_estimators": 250, "val_mae": float(best_mae)},
    )


def train_lightgbm_tweedie(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> TrainedModelBundle:
    """Train LightGBM Tweedie regressor, tuning variance power p in [1.1, 1.6] on val MAE."""
    pre = build_tree_preprocessor()
    X_tr = pre.fit_transform(X_train)
    X_va = pre.transform(X_val)

    best_power = 1.3
    best_mae = float("inf")
    best_model = None
    for power in (1.1, 1.2, 1.3, 1.4, 1.5, 1.6):
        candidate = lgb.LGBMRegressor(
            objective="tweedie",
            tweedie_variance_power=power,
            learning_rate=0.03,
            n_estimators=1500,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
        )
        candidate.fit(
            X_tr,
            y_train,
            eval_set=[(X_va, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        preds = np.clip(candidate.predict(X_va), 0.0, None)
        mae = mean_absolute_error(y_val, preds)
        if mae < best_mae:
            best_mae = mae
            best_power = power
            best_model = candidate

    return TrainedModelBundle(
        name="LightGBM Tweedie",
        role="Proposed Primary (Track A)",
        model=best_model,
        preprocessor=pre,
        params={
            "tweedie_variance_power": best_power,
            "best_iteration": int(getattr(best_model, "best_iteration_", 0) or 0),
            "val_mae": float(best_mae),
        },
    )


def train_xgboost_tweedie(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> TrainedModelBundle:
    """Train XGBoost Tweedie regressor, tuning variance power on val MAE."""
    pre = build_tree_preprocessor()
    X_tr = pre.fit_transform(X_train)
    X_va = pre.transform(X_val)

    best_power = 1.3
    best_mae = float("inf")
    best_model = None
    for power in (1.2, 1.3, 1.4, 1.5):
        candidate = XGBRegressor(
            objective="reg:tweedie",
            tweedie_variance_power=power,
            learning_rate=0.03,
            n_estimators=1500,
            max_depth=5,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            early_stopping_rounds=50,
            eval_metric=f"tweedie-nloglik@{power}",
        )
        candidate.fit(X_tr, y_train, eval_set=[(X_va, y_val)], verbose=False)
        preds = np.clip(candidate.predict(X_va), 0.0, None)
        mae = mean_absolute_error(y_val, preds)
        if mae < best_mae:
            best_mae = mae
            best_power = power
            best_model = candidate

    return TrainedModelBundle(
        name="XGBoost Tweedie",
        role="GBDT Tweedie Benchmark",
        model=best_model,
        preprocessor=pre,
        params={
            "tweedie_variance_power": best_power,
            "best_iteration": int(getattr(best_model, "best_iteration", 0) or 0),
            "val_mae": float(best_mae),
        },
    )


def train_two_stage_hurdle(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> TrainedModelBundle:
    """Train Two-Stage Hurdle pipeline (Classifier + Conditional log1p Regressor)."""
    hurdle = TwoStageHurdleRegressor(random_state=RANDOM_SEED)
    hurdle.fit(X_train, y_train, X_val=X_val, y_val=y_val)
    val_preds = hurdle.predict(X_val)
    val_mae = mean_absolute_error(y_val, val_preds)
    val_pr_auc = average_precision_score((y_val > 0.0).astype(int), hurdle.predict_proba(X_val))

    return TrainedModelBundle(
        name="Two-Stage Hurdle",
        role="Proposed Primary (Track B)",
        model=hurdle,
        preprocessor=None,
        params={
            "prob_cutoff": float(hurdle.best_cutoff_),
            "smearing_factor": float(hurdle.best_smearing_),
            "val_mae": float(val_mae),
            "val_stage1_pr_auc": float(val_pr_auc),
        },
    )


def train_lightgbm_quantile(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    quantile: float,
) -> TrainedModelBundle:
    """Train LightGBM regressor using quantile loss for uncertainty quantification."""
    pre = build_tree_preprocessor()
    X_tr = pre.fit_transform(X_train)
    X_va = pre.transform(X_val)

    model = lgb.LGBMRegressor(
        objective="quantile",
        alpha=quantile,
        learning_rate=0.05,
        n_estimators=1000,
        num_leaves=31,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_tr,
        y_train,
        eval_set=[(X_va, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    return TrainedModelBundle(
        name=f"LightGBM Quantile {int(quantile * 100)}",
        role="Uncertainty Quantification",
        model=model,
        preprocessor=pre,
        params={"quantile": quantile, "best_iteration": int(model.best_iteration_ or 0)},
    )
