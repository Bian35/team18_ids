from pathlib import Path

# Resolve paths from this module so every entry point uses the same data and model.
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
PREPARED_DIR = DATA_DIR / "prepared"
DEMO_DIR = DATA_DIR / "demo"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

# A common seed makes sampling, splitting, training and demo selection repeatable.
SEED = 42
# The sample size applies before the train/test split. The demo uses a separate subset.
SAMPLE_ROWS = 20_000
TEST_FRACTION = 0.2
# The model file holds both classifiers, the input column order and training results.
MODEL_PATH = MODEL_DIR / "random_forest.joblib"

# Presets and uploads share this list of four demo files. The separate file with the
# true labels stays out of the prediction form.
DEMO_FILES = {
    "valid": ("Tuesday demo (valid file)", DEMO_DIR / "demo.csv"),
    "missing_column": ("Test: missing column", DEMO_DIR / "demo_missing_column.csv"),
    "invalid_value": ("Test: non-numeric value", DEMO_DIR / "demo_invalid_value.csv"),
    "impossible_value": (
        "Test: impossible value (negative packets)",
        DEMO_DIR / "demo_impossible_value.csv",
    ),
}
