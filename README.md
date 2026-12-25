# RainDepth — Exact Rainfall Depth (mm) Prediction Using Machine Learning

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Tweedie%20%26%20Hurdle-028090)](https://lightgbm.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Tweedie-1C7293)](https://xgboost.readthedocs.io/)
[![Tests](https://img.shields.io/badge/Validation-5%2F5%20TC--01..05%20Passed-2C5F2D)](tests/test_pipeline.py)

**RainDepth** is an end-to-end, leakage-free machine learning pipeline for forecasting **next-day exact rainfall depth (mm)** from daily meteorological station observations. Rather than framing precipitation as a binary Rain/No-Rain classification task or applying naive MSE regression (which predicts constant false drizzle on dry days), RainDepth explicitly models **zero-inflated, heavy-tailed rainfall** using **Single-Stage Tweedie GBDTs** and a **Two-Stage Hurdle (Classifier + Conditional `log1p` Regressor)** architecture.

---

## Why Standard Regression Fails on Daily Rainfall (mm)

Daily rainfall data exhibits three structural challenges that break conventional regression pipelines:

1. **Zero-Inflation (`0 mm` spike):** In Bhopal, India (2010–2025), **62.2%** of days record `0.0 mm` rainfall. Ordinary squared-error models (`Ridge`, default `Random Forest`) emit chronic false drizzle (`0.3–1.5 mm`) on dry days.
2. **Heavy Right Skew:** Extreme monsoon events (`>50 mm`, up to `>100 mm`) create high-variance tails that distort MSE gradients.
3. **Temporal Leakage Risk:** Randomly shuffling rows into K-fold CV leaks future synoptic conditions into training; rolling statistics and imputers must remain strictly causal and train-only.

![Zero-Inflated Rainfall Distribution and Monthly Monsoon Profile](reports/figures/01_rainfall_distribution_eda.png)

---

## System Architecture

RainDepth enforces a strict chronological pipeline (`Train < Validation < Test`) and benchmarks two primary distribution-aware architectures against naive and classical baselines:

- **Track A — Single-Stage Tweedie GBDT (`LightGBM Tweedie` & `XGBoost Tweedie`):**
  Uses a Compound Poisson–Gamma Tweedie loss (`tweedie_variance_power` $p \in [1.1, 1.6]$ tuned on validation MAE) to jointly model the discrete probability mass at `0 mm` and the continuous positive rainfall tail.
- **Track B — Two-Stage Hurdle Pipeline (`TwoStageHurdleRegressor`):**
  - **Stage 1 (Rain Occurrence):** LightGBM binary classifier estimating $p = P(\text{Rain} > 0 \mid X)$ across all days (`PR-AUC = 0.948`, `ROC-AUC = 0.954` on held-out test).
  - **Stage 2 (Conditional Intensity):** LightGBM regressor trained **solely on rainy rows** predicting $\log(1 + \text{mm})$, inverted via $\text{expm1}$ with Duan smearing calibration (`1.196`) and validation-tuned probability gating (`cutoff = 0.45`).

---

## Dataset & Causal Feature Engineering

- **Source:** [Open-Meteo Historical Weather API](https://open-meteo.com/) for **Bhopal, India** (`23.2599° N, 77.4126° E`, `Asia/Kolkata`)
- **Span:** `2010-01-01` to `2025-12-31` (**5,844** daily records; **62.2%** dry days; **61** heavy storm days `>50 mm`)
- **Forecast Target:** `target_rain_mm` at day $t+1$ predicted strictly from meteorological features available up to day $t$ (`63` engineered features):
  - **Calendar Cycles:** Deterministic `sin`/`cos` day-of-year and month encodings for the target date.
  - **Atmospheric Physics:** `dew_point_spread` ($T - T_d$), `temp_range`, zonal/meridional wind vectors (`wind_u`, `wind_v`), `gust_ratio`, and `humidity_pressure_ratio`.
  - **Synoptic Tendencies:** 1-day and 3-day barometric pressure deltas (`pressure_delta_1d`, `pressure_delta_3d`), humidity delta, and temperature delta.
  - **Lags & Causal Rolling Windows:** 1–7 day lags of rainfall, humidity, pressure, cloud cover, temperature, and wind; 3d/7d/14d causal rolling sums/means/wet-day counts; and `days_since_rain`.

### Chronological Data Splits (Zero Leakage)

| Split | Date Range | Rows | Role |
|---|---|---:|---|
| **Train** | `2010-01-08` → `2021-03-15` | 4,085 (70%) | Fit imputers, scalers, and model parameters |
| **Validation** | `2021-03-16` → `2023-08-07` | 875 (15%) | Early stopping, Tweedie power, alpha, and hurdle cutoff tuning |
| **Test (Held-Out)** | `2023-08-08` → `2025-12-30` | 876 (15%) | Final unbiased benchmark (`58.4%` dry days) |

---

## Test Benchmark Results

| Model | Role | Test MAE (mm) [95% CI] | Test RMSE (mm) | Dry False Drizzle (>0.1 mm) | Dry MAE (mm) | Light (0.1–10 mm) MAE |
|---|---|---:|---:|---:|---:|---:|
| Persistence | Naive Baseline | 2.524 [2.147, 2.922] | 6.340 | 8.6% | 0.137 | 3.681 |
| Training Mean | Climatology Baseline | 4.761 [4.411, 5.145] | 7.320 | 100.0% | 3.472 | 2.581 |
| Ridge Regression | Linear Baseline | 2.775 [2.497, 3.111] | 5.413 | 53.9% | 0.878 | 3.854 |
| Random Forest | Bagging Ensemble | 2.493 [2.191, 2.838] | 5.560 | 39.5% | 0.317 | 3.910 |
| **LightGBM Tweedie** (`p=1.4`) | Proposed Primary (Track A) | 2.244 [1.940, 2.599] | 5.520 | 28.7% | 0.198 | 2.858 |
| **XGBoost Tweedie** (`p=1.4`) | GBDT Tweedie Benchmark | 2.260 [1.946, 2.625] | 5.510 | 32.4% | 0.218 | 3.048 |
| **Two-Stage Hurdle** | **Proposed Primary (Track B)** | **2.182 [1.878, 2.524]** | **5.502** | **7.4%** | **0.122** | **2.635** |
| LightGBM Quantile 10 (P10) | Uncertainty Lower Bound | 2.849 [2.439, 3.346] | 7.443 | 1.8% | 0.007 | 2.142 |
| LightGBM Quantile 90 (P90) | Uncertainty Upper Bound | 4.127 [3.709, 4.601] | 7.820 | 57.8% | 0.941 | 7.632 |

> Full intensity-bucketed breakdowns (Dry `0 mm`, Light `0.1–10 mm`, Moderate `10–50 mm`, Heavy `>50 mm`) and bootstrap confidence intervals are saved in [`reports/metrics_summary.json`](reports/metrics_summary.json) and [`reports/evaluation_report.md`](reports/evaluation_report.md).

### Visual Diagnostics

| Benchmark Comparison | Intensity-Bucketed MAE |
|---|---|
| ![Model Benchmark Comparison](reports/figures/02_model_benchmark_comparison.png) | ![Intensity Bucket MAE](reports/figures/03_intensity_bucket_mae.png) |

| Actual vs. Predicted (Test Storm Window) | SHAP Top-15 Feature Attributions |
|---|---|
| ![Actual vs Predicted](reports/figures/04_actual_vs_predicted.png) | ![SHAP Feature Importance](reports/figures/05_shap_feature_importance.png) |

---

## Project Structure

```text
RainDepth/
├── data/
│   └── bhopal_weather_raw.csv       # 2010-2025 Open-Meteo daily station logs (Bhopal, India)
├── models/                          # Generated Joblib model bundles (created by run_pipeline.py)
├── reports/
│   ├── figures/                     # EDA, benchmark, bucket MAE, actual-vs-pred, SHAP & PR curve
│   ├── evaluation_report.md         # Markdown summary of chronological splits & benchmark
│   └── metrics_summary.json         # Full metrics, 95% bootstrap CIs & bucket breakdowns
├── src/
│   ├── config.py                    # Station metadata, schema, split ratios & evaluation buckets
│   ├── data_loader.py               # Open-Meteo archive ingestion & physical schema validation
│   ├── features.py                  # Strictly causal lag, rolling, synoptic & cyclical features
│   ├── preprocessing.py             # Chronological Train/Val/Test split & train-only pipelines
│   ├── models.py                    # Baselines, Tweedie, Two-Stage Hurdle & Quantile models
│   ├── pipeline.py                  # Unified RainDepthInferencePipeline wrapper
│   ├── schemas.py                   # Pandera RawWeatherSchema validation
│   ├── serve.py                     # FastAPI /health and /predict serving endpoints
│   ├── evaluate.py                  # Bucketed metrics, bootstrap CIs, SHAP & figure generation
│   └── train.py                     # End-to-end training & serialization orchestrator
├── tests/
│   ├── test_causality.py            # Target alignment & lag causality unit tests
│   └── test_pipeline.py             # Automated TC-01..TC-07 validation, schema & API tests
├── predict.py                       # Saved-model CLI for next-day mm inference
├── pytest.ini                       # Pytest configuration
├── requirements.txt                 # Pinned Python dependencies
└── run_pipeline.py                  # End-to-end training & evaluation entrypoint
```

---

## Quickstart

### 1. Create Environment & Install Dependencies

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\pip.exe install -r requirements.txt

# Linux / macOS
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Training, Evaluation & Plot Generation

Uses cached `data/bhopal_weather_raw.csv` (or pass `--refresh-data` to re-fetch from Open-Meteo), trains all 7 models, exports Joblib bundles to `models/`, and refreshes `reports/`:

```bash
.venv\Scripts\python.exe run_pipeline.py
```

### 3. Run Automated Validation Tests (`TC-01` – `TC-05`)

```bash
.venv\Scripts\pytest.exe -v
```

| Test Case | Verification Check |
|---|---|
| `TC-01` | Zero NaN targets, physical `RH ∈ [0, 100]`, non-negative rainfall |
| `TC-02` | Strict chronological split boundaries & future-mutation feature invariance |
| `TC-03` | Non-negative predictions (`>= 0.0 mm`) across all serialized models |
| `TC-04` | Dry-day false drizzle & Dry MAE of Tweedie/Hurdle strictly below Ridge baseline |
| `TC-05` | Finite MAE, RMSE, and bias logged on heavy storm events (`>50 mm`) |

### 4. Run Saved-Model Inference & FastAPI Server

```bash
# CLI inference on recent rows
.venv\Scripts\python.exe predict.py --model-file two_stage_hurdle.joblib --last-n 10

# Start FastAPI prediction server (/health, /predict)
.venv\Scripts\uvicorn.exe src.serve:app --host 0.0.0.0 --port 8000
```
