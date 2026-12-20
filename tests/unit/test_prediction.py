import pandas as pd
import pytest

from ids.data.validation import read_prediction_file, read_test_file, validate_features
from ids.ml.prediction import predict_file


def test_valid_file_prediction_count(small_demo, record_case):
    # Each of the three valid records should produce one prediction.
    result = predict_file(small_demo["bundle"], small_demo["path"])
    record_case(
        "A valid 3-record file is accepted and produces 3 predictions",
        f"Accepted; {result['total']} predictions",
        requirement="R1",
    )
    assert result["total"] == len(result["predictions"]) == 3


def test_predictions_are_binary(small_demo, record_case):
    # The sequence also catches a model that always predicts the same class.
    result = predict_file(small_demo["bundle"], small_demo["path"])
    predictions = [row["prediction"] for row in result["predictions"]]
    record_case(
        "Every prediction is 0 or 1; the known example gives [0, 1, 1]",
        predictions,
        requirement="R3",
    )
    assert predictions == [0, 1, 1]
    assert set(predictions) <= {0, 1}


# Run each invalid value as a separate test case.
@pytest.mark.parametrize("value", ["wrong", "", "NaN", "inf", "-inf", "1e99"])
def test_invalid_numeric_values(small_demo, record_case, value):
    path = small_demo["directory"] / "bad_number.csv"
    path.write_text(f"Flow Duration,Total Fwd Packets\n0,{value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="needs a finite number") as problem:
        read_prediction_file(path, small_demo["bundle"]["feature_names"])
    record_case(
        "Reject the file and name the record and column of the invalid value",
        str(problem.value),
        requirement="R2",
    )


# Each value is numeric but breaks a column rule. The error should identify record 2.
@pytest.mark.parametrize(
    "column, value, message",
    [
        ("Total Fwd Packets", "-5", "must be a whole number of 0 or more"),
        ("Flow Duration", "-1", "must be a number of 0 or more"),
    ],
)
def test_impossible_values_are_rejected(small_demo, record_case, column, value, message):
    data = pd.read_csv(small_demo["path"]).astype(object)
    data.loc[1, column] = value
    path = small_demo["directory"] / "impossible.csv"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match=message) as problem:
        read_prediction_file(path, small_demo["bundle"]["feature_names"])
    record_case(
        "Reject a negative count or duration and name record 2 and the column",
        str(problem.value),
        requirement="R2",
    )
    assert "Record 2" in str(problem.value) and column in str(problem.value)


def test_decimal_counts_are_rejected(small_demo, record_case):
    # Packet counts must be integers, while flow durations can include fractions.
    data = pd.read_csv(small_demo["path"]).astype(object)
    # Record 1 should pass validation, and record 2 should trigger the error.
    data.loc[0, "Flow Duration"] = "2.5"
    data.loc[1, "Total Fwd Packets"] = "1.5"
    path = small_demo["directory"] / "decimal.csv"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="whole number") as problem:
        read_prediction_file(path, small_demo["bundle"]["feature_names"])
    record_case(
        "Reject 1.5 packets (record 2) but accept a decimal duration",
        str(problem.value),
        requirement="R2",
    )
    assert "Record 2, column 'Total Fwd Packets'" in str(problem.value)


def test_port_and_window_rules(record_case):
    # Port 65535 is valid. A window of -1 means no measurement was recorded.
    names = ["Destination Port", "Init_Win_bytes_forward"]
    accepted = validate_features(pd.DataFrame([[22, -1], [65535, 0]], columns=names), names)
    outcomes = {}
    for port, window in [(70000, 0), (21.5, 0), (22, -2)]:
        frame = pd.DataFrame([[port, window]], columns=names)
        with pytest.raises(ValueError) as problem:
            validate_features(frame, names)
        outcomes[f"{port}/{window}"] = str(problem.value)
    record_case(
        "Accept ports 0-65535 and window -1; reject port 70000, port 21.5 and window -2",
        {"accepted_rows": len(accepted), "rejected": outcomes},
    )
    assert len(accepted) == 2 and len(outcomes) == 3


def test_answer_label_is_rejected(small_demo, record_case):
    # A Label column would reveal the answers to the classifier.
    data = pd.read_csv(small_demo["path"])
    data["Label"] = [0, 1, 1]
    path = small_demo["directory"] / "with_answers.csv"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Remove the Label") as problem:
        read_prediction_file(path, small_demo["bundle"]["feature_names"])
    record_case("Reject answer labels in prediction inputs", str(problem.value))


def test_reordered_columns_are_aligned(small_demo, record_case):
    path = small_demo["directory"] / "reordered.csv"
    # Swapping the columns tests whether the reader aligns features by name.
    pd.read_csv(small_demo["path"]).iloc[:, ::-1].to_csv(path, index=False)
    result = predict_file(small_demo["bundle"], path)
    actual = [row["prediction"] for row in result["predictions"]]
    record_case("Align columns by name and keep predictions [0, 1, 1]", actual)
    assert actual == [0, 1, 1]


# Each structural error has its own message so the user can locate the problem.
@pytest.mark.parametrize(
    "contents, message",
    [
        ("Flow Duration,Total Fwd Packets\n", "at least one record"),
        ("Flow Duration,Flow Duration\n0,1\n", "Duplicate column"),
        ("Flow Duration,Total Fwd Packets,Extra\n0,1,2\n", "Unexpected columns"),
        ("Flow Duration,Total Fwd Packets\n0,1,extra\n", "wrong number of CSV fields"),
    ],
)
def test_invalid_csv_structure(small_demo, record_case, contents, message):
    path = small_demo["directory"] / "bad_structure.csv"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=message) as problem:
        read_prediction_file(path, small_demo["bundle"]["feature_names"])
    record_case("Reject the invalid CSV with a clear explanation", str(problem.value))


def test_large_file_is_rejected(small_demo, record_case):
    # One extra record takes the demo past its 2,000-record limit.
    path = small_demo["directory"] / "large.csv"
    path.write_text("Flow Duration,Total Fwd Packets\n" + "0,1\n" * 2001, encoding="utf-8")
    with pytest.raises(ValueError, match="at most 2,000 records") as problem:
        read_prediction_file(path, small_demo["bundle"]["feature_names"])
    record_case("Reject files above 2,000 records", str(problem.value))


def test_test_file_with_extra_field_is_rejected(small_demo, record_case):
    # Record 2 has four fields, but the header defines only three.
    path = small_demo["directory"] / "wide_test.csv"
    path.write_text(
        "Flow Duration,Total Fwd Packets,Label\n0,1,0\n0,10,1,999\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="wrong number of CSV fields") as problem:
        read_test_file(path, small_demo["bundle"]["feature_names"])
    record_case("Reject a test file whose row is wider than its header", str(problem.value))
