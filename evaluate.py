"""Evaluate the saved models on a labelled CSV."""

import argparse
from pathlib import Path

from ids.config import PREPARED_DIR
from ids.formatting import percent
from ids.workflows import run_evaluation


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate both saved models without retraining."
    )
    # The default test file includes the true labels needed for scoring.
    parser.add_argument("--test", type=Path, default=PREPARED_DIR / "test.csv")
    args = parser.parse_args()
    try:
        # The saved flag tells us whether the dashboard results were updated.
        results, saved = run_evaluation(args.test)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for name, scores in results["models"].items():
        display = {
            key: percent(scores[key])
            for key in ["accuracy", "precision", "recall", "f1"]
        }
        print(name, display)
    if saved:
        print("Saved to reports/metrics.json and reports/model_results.md.")
    else:
        print("Custom file: results shown above only; the official results were not changed.")


if __name__ == "__main__":
    main()
