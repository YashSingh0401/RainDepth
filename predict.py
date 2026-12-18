"""Inference script using saved Joblib rainfall prediction models."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.config import DATE_COL, MODELS_DIR, RAW_DATA_PATH, TARGET_COL
from src.features import build_feature_dataframe


def predict_from_csv(
    input_csv: Path = RAW_DATA_PATH,
    model_file: str = "lightgbm_tweedie.joblib",
    last_n: int = 10,
) -> pd.DataFrame:
    """Load a saved model bundle and predict next-day rainfall (mm) for recent rows."""
    bundle = joblib.load(MODELS_DIR / model_file)
    feature_cols = joblib.load(MODELS_DIR / "feature_columns.joblib")

    raw_df = pd.read_csv(input_csv, parse_dates=[DATE_COL])
    feat_df = build_feature_dataframe(raw_df)
    tail_df = feat_df.tail(last_n).copy()

    preds = bundle.predict(tail_df[feature_cols])
    out = tail_df[[DATE_COL, "target_date", TARGET_COL]].copy()
    out["predicted_rain_mm"] = preds.round(3)
    out["model"] = bundle.name
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run saved rainfall model inference.")
    parser.add_argument("--input-csv", type=Path, default=RAW_DATA_PATH)
    parser.add_argument(
        "--model-file",
        type=str,
        default="lightgbm_tweedie.joblib",
        help="Model filename inside models/ (e.g. lightgbm_tweedie.joblib, two_stage_hurdle.joblib)",
    )
    parser.add_argument("--last-n", type=int, default=10)
    args = parser.parse_args()

    result = predict_from_csv(args.input_csv, args.model_file, args.last_n)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
