import csv
import io
from pathlib import Path

import numpy as np
import pandas as pd

from ids.data.rules import impossible_cells, missing_cells, rule_text, to_numbers

# The record limit applies to interactive demos. Evaluation uses the full test set.
MAX_RECORDS = 2000


def shown(value):
    """Format a cell for display, including a description for an empty value."""
    if pd.isna(value) or str(value).strip() == "":
        return "an empty cell"
    return repr(str(value).strip())


def describe_problem(raw, numbers, feature_names):
    """Describe the first invalid cell, or return None if all cells are valid."""
    # Keep the original text for the error message even when numeric conversion fails.
    missing = missing_cells(numbers)
    impossible = impossible_cells(numbers)
    problems = missing | impossible
    if not problems.any():
        return None
    # Report the first problem by record number and count the remaining errors.
    row, column = np.argwhere(problems)[0]
    name = feature_names[column]
    found = shown(raw.iloc[row][name])
    if missing[row, column]:
        message = f"Record {row + 1}, column '{name}' needs a finite number (found {found})."
    else:
        message = f"Record {row + 1}, column '{name}' must be {rule_text(name)} (found {found})."
    extra = int(problems.sum()) - 1
    if extra:
        message += f" {extra} more invalid value{'s' if extra > 1 else ''} found."
    return message


def validate_features(data, feature_names):
    """Validate the features and put them in training order."""
    data = data.copy()
    data.columns = [str(name).strip() for name in data.columns]
    columns = list(data.columns)
    # Trim whitespace first so names that differ only in spacing count as duplicates.
    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate column names are not allowed.")
    # The evaluation reader separates the true labels before this step.
    if "Label" in columns:
        raise ValueError("Remove the Label answer column from prediction inputs.")

    # Compare names to catch a missing feature even if another column takes its place.
    missing = [name for name in feature_names if name not in columns]
    extra = [name for name in columns if name not in feature_names]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    if extra:
        raise ValueError("Unexpected columns: " + ", ".join(extra))
    if data.empty:
        raise ValueError("The demo file needs at least one record.")

    # Match each value to the feature position the model learned during training.
    raw = data.loc[:, feature_names]
    numbers = to_numbers(raw)
    # Reject the file as a whole so alert numbers always refer to the original records.
    problem = describe_problem(raw, numbers, feature_names)
    if problem:
        raise ValueError(problem)
    return numbers


def read_csv_strictly(source, max_records=None):
    """Read a CSV from a path or uploaded bytes and check each row's width."""
    try:
        if isinstance(source, bytes):
            stream = io.StringIO(source.decode("utf-8-sig"), newline="")
        else:
            path = Path(source)
            if not path.is_file():
                raise ValueError(f"File not found: {path.name}")
            stream = path.open(encoding="utf-8-sig", newline="")

        with stream as file:
            reader = csv.reader(file, strict=True)
            columns = next(reader, [])
            records = []
            # An extra comma can shift later fields out of alignment with the header.
            for number, record in enumerate(reader, start=1):
                if len(record) != len(columns):
                    raise ValueError(
                        f"Record {number} has the wrong number of CSV fields."
                    )
                records.append(record)
                if max_records is not None and len(records) > max_records:
                    raise ValueError(
                        f"Use a small demo file with at most {max_records:,} records."
                    )
    except (OSError, UnicodeError, csv.Error) as error:
        raise ValueError("The file could not be read as a UTF-8 CSV.") from error
    return pd.DataFrame(records, columns=columns)


def read_prediction_file(source, feature_names):
    """Read an unlabelled demo CSV in the model's input order."""
    data = read_csv_strictly(source, max_records=MAX_RECORDS)
    return validate_features(data, feature_names)


def read_test_file(file_path, feature_names):
    """Read a labelled evaluation set containing both normal and attack flows."""
    test = read_csv_strictly(file_path)
    if "Label" not in test:
        raise ValueError("The test file needs a Label column with both 0 and 1.")
    labels = pd.to_numeric(test["Label"], errors="coerce")
    if not labels.isin([0, 1]).all() or labels.nunique() != 2:
        raise ValueError("The test file needs a Label column with both 0 and 1.")
    # Validate the features separately, then restore the labels for scoring.
    features = validate_features(test.drop(columns="Label"), feature_names)
    features["Label"] = labels.astype(int)
    return features
