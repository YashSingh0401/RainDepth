"""CLI entrypoint to run the end-to-end Rainfall Prediction ML pipeline."""

from __future__ import annotations

import argparse
import json

from src.train import run_training_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Rainfall Prediction ML models.")
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Re-download historical daily weather logs from Open-Meteo.",
    )
    args = parser.parse_args()

    summary = run_training_pipeline(force_refresh_data=args.refresh_data)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
