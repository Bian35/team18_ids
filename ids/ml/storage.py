from pathlib import Path

import joblib


def load_model(model_path):
    if not Path(model_path).is_file():
        raise ValueError(
            "The model is missing. Run train.py before starting the dashboard."
        )
    # Only load trusted model files produced by the training workflow. Uploaded CSVs go
    # through the data reader.
    return joblib.load(model_path)


def save_model(bundle, model_path):
    model_path.parent.mkdir(parents=True, exist_ok=True)
    # Level 3 compression keeps the saved model small while limiting write time.
    joblib.dump(bundle, model_path, compress=3)
