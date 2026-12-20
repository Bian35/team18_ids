import pandas as pd

from ids.config import DEMO_DIR, MODEL_PATH, PREPARED_DIR, REPORT_DIR, SAMPLE_ROWS
from ids.data.demo import write_demo_files
from ids.data.preparation import (
    class_counts,
    held_out_label_names,
    read_and_clean,
    save_split,
    select_sample,
    split_sample,
)
from ids.data.validation import read_test_file
from ids.ml.evaluation import evaluate_models
from ids.ml.storage import load_model, save_model
from ids.ml.training import port_dependence_check, train_models
from ids.reporting.data_summary import write_data_summary, write_versions
from ids.reporting.evaluation import write_evaluation


def evaluate_and_save(bundle, test, label_names=None):
    """Evaluate both models and save the results in JSON and Markdown."""
    results = evaluate_models(bundle, test, label_names)
    write_evaluation(results, REPORT_DIR)
    return results


def run_training(source_path, rows=SAMPLE_ROWS):
    # Split the cleaned data before fitting the feature selector or either classifier.
    print("1/5 Reading and cleaning Tuesday data...", flush=True)
    # Keep the original attack types alongside the binary training labels.
    clean, summary, label_names = read_and_clean(source_path)
    sample = select_sample(clean, rows)
    train, test = split_sample(sample)
    # Use the source indices to recover the attack types in the shuffled test order.
    test_names = label_names.loc[test.index].reset_index(drop=True)
    summary.update(
        {
            "selected": class_counts(sample["Label"]),
            "train": class_counts(train["Label"]),
            "test": class_counts(test["Label"]),
            "test_label_counts": {
                str(k): int(v) for k, v in test_names.value_counts().items()
            },
        }
    )
    # Save the source row mapping separately from the feature tables.
    save_split(train, test, label_names, PREPARED_DIR)
    write_data_summary(summary, REPORT_DIR)

    # Count all input features before the pipeline removes constant columns.
    feature_count = len(train.columns) - 1
    print(
        f"2/5 Training on {len(train):,} rows and {feature_count} features...",
        flush=True,
    )
    # Both models use the same training rows.
    bundle = train_models(train)

    print(
        "3/5 Checking port dependence with 5-fold cross-validation on the training set...",
        flush=True,
    )
    # Store the cross-validation results and the normal flow count used to estimate
    # daily false alarms.
    bundle["training_checks"] = {
        "port_check": port_dependence_check(train),
        "source_normal_flows": summary["before_cleaning"]["normal"],
    }
    # Evaluation and the dashboard share this fitted model.
    save_model(bundle, MODEL_PATH)

    print(
        f"4/5 Evaluating both models on the same {len(test):,} held-out rows...",
        flush=True,
    )
    # Score both classifiers on the held-out rows.
    results = evaluate_and_save(bundle, test, test_names)
    # The demo reuses test flows, so it provides no independent estimate of accuracy.
    write_demo_files(test, test_names, DEMO_DIR)
    write_versions(REPORT_DIR)
    print(
        "5/5 Saved the model, demo files, data counts, comparison table and confusion matrix."
    )
    return results


def check_not_training_data(test, feature_names):
    """Reject evaluation records that match a saved training feature vector."""
    train_path = PREPARED_DIR / "train.csv"
    # The overlap check needs a local copy of the training set.
    if not train_path.is_file():
        return
    train = read_test_file(train_path, feature_names)
    # Use a common numeric type so equal integers and floats hash alike.
    train_values = train[feature_names].astype(float)
    test_values = test[feature_names].astype(float)
    # Compare feature values alone. Row numbers and labels can differ across files.
    train_rows = set(pd.util.hash_pandas_object(train_values, index=False))
    test_rows = pd.util.hash_pandas_object(test_values, index=False)
    overlap = int(test_rows.isin(train_rows).sum())
    if overlap:
        raise ValueError(
            f"{overlap:,} of {len(test):,} records also appear in the training set. "
            "Evaluate on held-out data only."
        )


def run_evaluation(test_path):
    """Score a labelled CSV and return the results and whether they were saved.

    Only the project's held-out test file updates the dashboard and reports. Other files
    produce a result for the command line.
    """
    # Reuse the fitted model and the feature order stored with it.
    bundle = load_model(MODEL_PATH)
    test = read_test_file(test_path, bundle["feature_names"])
    check_not_training_data(test, bundle["feature_names"])

    # Resolve both paths so relative and absolute references to the test file agree.
    is_official_test_set = test_path.resolve() == (PREPARED_DIR / "test.csv").resolve()
    if not is_official_test_set:
        return evaluate_models(bundle, test), False

    # The saved attack types follow the order of the original held-out file.
    label_names = held_out_label_names(PREPARED_DIR / "split_rows.csv", len(test))
    return evaluate_and_save(bundle, test, label_names), True
