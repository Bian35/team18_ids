import json

import joblib
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from ids.web import create_app


# Pytest injects these fixtures by name. Each test defines its own assertions.
@pytest.fixture
def record_case(record_property):
    """Record expected and observed values for the test results table."""

    def record(expected, actual, requirement=None):
        if requirement:
            record_property("requirement", requirement)
        record_property("expected", expected)
        record_property(
            "actual",
            (
                json.dumps(actual, ensure_ascii=False)
                if not isinstance(actual, str)
                else actual
            ),
        )

    return record


@pytest.fixture
def small_demo(tmp_path):
    # The small dataset gives the dashboard tests a predictable set of alerts.
    features = pd.DataFrame(
        {"Flow Duration": [0, 0, 0, 0], "Total Fwd Packets": [1, 2, 10, 11]}
    )
    # A single split on packet count separates the two classes.
    classifier = DecisionTreeClassifier(max_depth=1, random_state=42)
    classifier.fit(features, [0, 0, 1, 1])
    bundle = {"classifier": classifier, "feature_names": list(features.columns)}
    model_path = tmp_path / "model.joblib"
    joblib.dump(bundle, model_path)
    valid = tmp_path / "valid.csv"
    # Packet counts of 1, 10 and 11 produce predictions of 0, 1 and 1 in that order.
    features.iloc[[0, 2, 3]].to_csv(valid, index=False)
    missing = tmp_path / "missing.csv"
    features.head(1).drop(columns="Total Fwd Packets").to_csv(missing, index=False)
    invalid = tmp_path / "invalid.csv"
    invalid.write_text("Flow Duration,Total Fwd Packets\n0,wrong\n", encoding="utf-8")
    impossible = tmp_path / "impossible.csv"
    impossible.write_text("Flow Duration,Total Fwd Packets\n0,-5\n", encoding="utf-8")
    # Point the app at the temporary model and CSVs for this test.
    config = {
        "TESTING": True,
        "MODEL_PATH": model_path,
        "METRICS_PATH": tmp_path / "no_metrics.json",
        "DEMO_FILES": {
            "valid": ("Valid synthetic file", valid),
            "missing_column": ("Missing column", missing),
            "invalid_value": ("Invalid value", invalid),
            "impossible_value": ("Impossible value", impossible),
        },
    }
    return {"bundle": bundle, "path": valid, "config": config, "directory": tmp_path}


@pytest.fixture
def client(small_demo):
    # Flask's test client sends requests directly to the app.
    return create_app(small_demo["config"]).test_client()
