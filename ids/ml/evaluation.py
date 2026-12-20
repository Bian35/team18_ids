import numpy as np
from scipy.stats import beta
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline


def feature_importance(bundle, top=5):
    """Rank the retained features by their importance to the fitted forest."""
    pipeline = bundle["classifier"]
    if not isinstance(pipeline, Pipeline):
        return []
    # Match each importance score to a feature retained by the selector.
    kept = pipeline.named_steps["drop_constant"].get_support()
    names = [n for n, k in zip(bundle["feature_names"], kept) if k]
    # Importance measures the weighted reduction in impurity across the trees. It does
    # not measure the change in accuracy.
    importances = pipeline.named_steps["forest"].feature_importances_
    ranked = sorted(zip(names, importances), key=lambda item: item[1], reverse=True)
    return [{"feature": n, "importance": float(v)} for n, v in ranked[:top]]


def upper_bound(events, trials, confidence=0.95):
    """Return the one-sided Clopper-Pearson upper bound on the event rate."""
    # With zero events in n trials, the 95% upper bound is roughly 3/n for large n.
    if trials == 0:
        return None
    if events >= trials:
        return 1.0
    # The beta quantile gives the exact one-sided binomial bound.
    return float(beta.ppf(confidence, events + 1, trials - events))


def scores_from_predictions(labels, predictions):
    """Compute binary scores and error rates with attacks as the positive class."""
    labels = np.asarray(labels).astype(int)
    predictions = np.asarray(predictions).astype(int)
    # Rows are actual classes and columns are predictions. Fixing the order to normal,
    # attack keeps all four cells even when a model predicts only one class.
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    return {
        "accuracy": (tp + tn) / len(labels),
        # Precision is undefined when the model raises no alerts.
        "precision": tp / (tp + fp) if tp + fp else None,
        # Recall measures the fraction of actual attacks detected.
        "recall": tp / (tp + fn) if tp + fn else None,
        # Computing F1 from counts gives the majority baseline a score of zero when
        # attacks are present, even though its precision is undefined.
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        # False alarms are a fraction of normal flows. Misses are a fraction of attacks.
        "false_alarm_rate": fp / (fp + tn) if fp + tn else None,
        "false_alarm_upper_95": upper_bound(fp, fp + tn),
        "miss_rate": fn / (fn + tp) if fn + tp else None,
        "miss_upper_95": upper_bound(fn, fn + tp),
    }


def model_scores(model, features, labels):
    """Return the scores and per-flow predictions from a fitted model."""
    # Reuse these predictions to identify the individual errors behind the scores.
    predictions = model.predict(features)
    return scores_from_predictions(labels, predictions), predictions


def describe_flow(row):
    """Summarise a flow by port, duration, packet count and payload size."""
    # Packet and byte totals include both directions.
    packets = row["Total Fwd Packets"] + row["Total Backward Packets"]
    payload = row["Total Length of Fwd Packets"] + row["Total Length of Bwd Packets"]
    return {
        "destination_port": int(row["Destination Port"]),
        "duration_ms": round(row["Flow Duration"] / 1000, 3),  # Microseconds to ms.
        "packets": int(packets),
        "payload_bytes": int(payload),
    }


def list_records(test, positions, label_names, limit=10):
    """Return a limited list of flow details for the selected test records."""
    rows = []
    # The limit applies only to the examples shown in the report.
    for position in positions[:limit]:
        # Record numbers start at 1 and exclude the header.
        row = {"test_row": int(position) + 1}
        if label_names is not None:
            row["type"] = str(label_names.iloc[position])
        row.update(describe_flow(test.iloc[position]))
        rows.append(row)
    return rows


def detection_by_type(predicted, label_names):
    """Count detections for each original attack type."""
    names = label_names.to_numpy()
    result = {}
    for name in sorted(set(names)):
        if name == "BENIGN":
            continue
        # Group the binary predictions by the original FTP and SSH labels after scoring.
        is_this_type = names == name
        result[name] = {
            "detected": int((predicted[is_this_type] == 1).sum()),
            "total": int(is_this_type.sum()),
        }
    return result


def error_analysis(test, labels, predicted, label_names=None):
    """Summarise false alarms, missed attacks and detections by attack type."""
    # Row positions link each error to its flow measurements and original label.
    missed = np.flatnonzero((labels == 1) & (predicted == 0))
    false_alarms = np.flatnonzero((labels == 0) & (predicted == 1))
    by_type = None
    if label_names is not None:
        by_type = detection_by_type(predicted, label_names)
    return {
        "by_attack_type": by_type,
        "missed": list_records(test, missed, label_names),
        "false_alarms": list_records(test, false_alarms, label_names),
    }


def evaluate_models(bundle, test, label_names=None):
    """Evaluate both fitted classifiers on the same held-out flows."""
    # Use the saved feature order and keep the true labels separate for scoring.
    features = test.loc[:, bundle["feature_names"]]
    labels = test["Label"].astype(int).to_numpy()
    baseline_scores, _ = model_scores(bundle["baseline"], features, labels)
    forest_scores, predicted = model_scores(bundle["classifier"], features, labels)
    # The port comparison comes from cross-validation on the training set.
    checks = bundle.get("training_checks", {})
    return {
        "positive_class": "attack = 1",
        "test_rows": len(test),
        "test_counts": {
            "normal": int((labels == 0).sum()),
            "attack": int((labels == 1).sum()),
        },
        "models": {
            "Majority baseline": baseline_scores,
            "Random forest": forest_scores,
        },
        "constant_features_removed": bundle.get("constant_features_removed", []),
        "top_features": feature_importance(bundle),
        "errors": error_analysis(test, labels, predicted, label_names),
        "port_check": checks.get("port_check"),
        "source_normal_flows": checks.get("source_normal_flows"),
        "undefined_scores": (
            "N/A means the denominator is zero. The majority baseline never predicts an "
            "attack, so its precision (TP / (TP + FP)) is 0/0 and undefined. Its recall "
            "and F1 are defined and equal 0 because attacks exist in the test set."
        ),
        "limitations": [
            "Optimistic split: the CSV has no session, host or timestamp fields, so the "
            "split is record-level. Similar flows from the same brute-force run can appear "
            "in both training and test sets, so scores on a new day or network are likely "
            "to be lower.",
            "Narrow coverage: the model has only seen Tuesday's lab traffic with two "
            "password-guessing attacks on FTP (port 21) and SSH (port 22). It relies "
            "heavily on the destination port, so it is untested on other attack types, "
            "other ports and real networks.",
        ],
    }
