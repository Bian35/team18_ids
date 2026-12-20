import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from ids.config import DEMO_DIR, MODEL_PATH, PREPARED_DIR, REPORT_DIR
from ids.ml.prediction import predict_file
from ids.ml.storage import load_model
from ids.web import create_app

# These integration tests use the model saved by the training workflow.
needs_model = pytest.mark.skipif(
    not MODEL_PATH.exists(), reason="Run train.py to create the real model and results."
)


@needs_model
def test_saved_training_and_test_are_separate(record_case):
    train = pd.read_csv(PREPARED_DIR / "train.csv")
    test = pd.read_csv(PREPARED_DIR / "test.csv")
    split_rows = pd.read_csv(PREPARED_DIR / "split_rows.csv")
    # Check both source row numbers and feature values because separate records can
    # describe identical flows.
    train_rows = set(split_rows.loc[split_rows["split"] == "train", "source_csv_row"])
    test_rows = set(split_rows.loc[split_rows["split"] == "test", "source_csv_row"])
    # Hash only the feature values. Similar flows may still span both sets.
    train_features = set(pd.util.hash_pandas_object(train.drop(columns="Label"), index=False))
    test_features = set(pd.util.hash_pandas_object(test.drop(columns="Label"), index=False))
    actual = {
        "train": len(train),
        "test": len(test),
        "shared_source_rows": len(train_rows & test_rows),
        "identical_feature_records": len(train_features & test_features),
    }
    record_case(
        "80/20 split; both classes in each; no shared source rows or identical records",
        actual,
    )
    assert len(train) == 4 * len(test)
    assert set(train["Label"]) == set(test["Label"]) == {0, 1}
    assert actual["shared_source_rows"] == 0
    assert actual["identical_feature_records"] == 0


@needs_model
def test_saved_metrics_match_independent_calculation(record_case):
    bundle = load_model(MODEL_PATH)
    test = pd.read_csv(PREPARED_DIR / "test.csv")
    predicted = bundle["classifier"].predict(test[bundle["feature_names"]])
    # Recompute the saved scores with scikit-learn's metric functions.
    actual = {
        "accuracy": accuracy_score(test["Label"], predicted),
        "precision": precision_score(test["Label"], predicted, zero_division=0),
        "recall": recall_score(test["Label"], predicted),
        "f1": f1_score(test["Label"], predicted),
    }
    saved = json.loads((REPORT_DIR / "metrics.json").read_text(encoding="utf-8"))
    saved = saved["models"]["Random forest"]
    record_case(
        "The four saved metrics equal scikit-learn's own calculation on the test set", actual
    )
    for key, value in actual.items():
        assert np.isclose(value, saved[key])


@needs_model
def test_real_demo_has_no_answer_labels(record_case):
    # Each input record should contribute to exactly one of the two class totals.
    demo = pd.read_csv(DEMO_DIR / "demo.csv")
    result = predict_file(load_model(MODEL_PATH), DEMO_DIR / "demo.csv")
    record_case(
        "Demo input has no Label column; counts add up; every prediction is 0 or 1",
        {
            "input_rows": len(demo),
            "total": result["total"],
            "normal": result["normal"],
            "attack": result["attack"],
        },
        requirement="R3",
    )
    assert "Label" not in demo
    assert len(demo) == result["total"] == result["normal"] + result["attack"]
    assert all(row["prediction"] in [0, 1] for row in result["predictions"])


@needs_model
def test_real_dashboard_matches_saved_model(record_case):
    # Compare the dashboard output with predictions from the saved model.
    bundle = load_model(MODEL_PATH)
    demo = pd.read_csv(DEMO_DIR / "demo.csv")
    predicted = bundle["classifier"].predict(demo[bundle["feature_names"]])
    # Matching totals can hide a row ordering error, so compare the record numbers too.
    expected_alerts = [number + 1 for number, value in enumerate(predicted) if value == 1]

    result = create_app().test_client().get("/api/predictions").json
    shown_alerts = [row["record"] for row in result["alerts"]]
    record_case(
        "Dashboard counts and alert list equal the saved model's own predictions",
        {"total": result["total"], "attack": result["attack"], "alerts": shown_alerts},
        requirement="R4",
    )
    assert result["total"] == len(demo)
    assert result["attack"] == int(predicted.sum())
    assert shown_alerts == expected_alerts


@needs_model
def test_training_file_cannot_be_used_for_evaluation(record_case):
    from ids.workflows import run_evaluation

    # Using the training file for evaluation should leave the held-out scores intact.
    metrics_before = (REPORT_DIR / "metrics.json").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="training set") as problem:
        run_evaluation(PREPARED_DIR / "train.csv")
    metrics_after = (REPORT_DIR / "metrics.json").read_text(encoding="utf-8")
    record_case(
        "Evaluating on train.csv is refused and the official results stay unchanged",
        {"error": str(problem.value), "results_unchanged": metrics_before == metrics_after},
    )
    assert metrics_before == metrics_after
