# Rainfall Prediction (Exact mm) Evaluation Report — Bhopal, India

## Chronological Split Summary
- **Train**: 2010-01-08 to 2021-03-15 (4085 rows)
- **Validation**: 2021-03-16 to 2023-08-07 (875 rows)
- **Test**: 2023-08-08 to 2025-12-30 (876 rows)
- **Test Dry-Day Rate (0 mm)**: 58.4%

## Test Benchmark Summary
| Model | Role | Test MAE (mm) | Test RMSE (mm) | Dry False Drizzle (>0.1mm) | Heavy (>50 mm) MAE |
|---|---|---:|---:|---:|---:|
| Persistence | Naive Baseline | 2.524 | 6.340 | 8.6% | 40.40 |
| Training Mean | Climatology Baseline | 4.761 | 7.320 | 100.0% | 74.63 |
| Ridge Regression | Linear Baseline | 2.775 | 5.413 | 53.9% | 55.10 |
| Random Forest | Bagging Ensemble | 2.493 | 5.560 | 39.5% | 57.22 |
| LightGBM Tweedie | Proposed Primary (Track A) | 2.244 | 5.520 | 28.7% | 64.26 |
| XGBoost Tweedie | GBDT Tweedie Benchmark | 2.260 | 5.510 | 32.4% | 65.64 |
| Two-Stage Hurdle | Proposed Primary (Track B) | 2.182 | 5.502 | 7.4% | 65.38 |
| LightGBM Quantile 10 | Uncertainty Quantification | 2.849 | 7.443 | 1.8% | 75.64 |
| LightGBM Quantile 90 | Uncertainty Quantification | 4.127 | 7.820 | 57.8% | 26.88 |

**Best Test MAE Model**: `Two-Stage Hurdle` (2.182 mm, 95% CI [1.878, 2.524])