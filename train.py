"""Prepare the Tuesday flows, train both models and report their test scores."""

import argparse
from pathlib import Path

from ids.config import SAMPLE_ROWS
from ids.formatting import percent
from ids.workflows import run_training


def main():
    parser = argparse.ArgumentParser(
        description="Prepare Tuesday data and train both models."
    )
    # The source is the full Tuesday CSV from CIC-IDS2017.
    parser.add_argument(
        "--source", type=Path, required=True, help="Path to the Tuesday CSV"
    )
    # The row count sets the sample size before the 80/20 train/test split.
    parser.add_argument("--rows", type=int, default=SAMPLE_ROWS)
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error("The source CSV was not found. Pass its full path with --source.")
    if not 5000 <= args.rows <= 20000:
        parser.error("Choose between 5,000 and 20,000 rows for this coursework.")

    # Training also saves the model, evaluation results and demo files.
    results = run_training(args.source, args.rows)
    for name, scores in results["models"].items():
        display = {
            key: percent(scores[key])
            for key in ["accuracy", "precision", "recall", "f1"]
        }
        print(name, display)
    print("Start the dashboard with: python app.py")


if __name__ == "__main__":
    main()
