import json

from ids.formatting import percent
from ids.ml.training import PORT_RULE, WITH_PORT, WITHOUT_PORT

METRICS = ["accuracy", "precision", "recall", "f1"]


def write_evaluation(results, output_dir):
    """Write the model scores and error analysis to JSON and Markdown."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # Keep the original precision in JSON and round percentages for display.
    (output_dir / "metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8", newline="\n"
    )
    (output_dir / "model_results.md").write_text(
        "\n".join(model_explanation(results)) + "\n", encoding="utf-8", newline="\n"
    )


def metric_row(name, scores):
    return f"| {name} | " + " | ".join(percent(scores[key]) for key in METRICS) + " |"


def flow_table(records):
    # Each example uses the record number from the held-out test file.
    lines = [
        "| Test row | Type | Port | Duration (ms) | Packets | Payload bytes |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for item in records:
        lines.append(
            f"| {item['test_row']} | {item.get('type', '-')} | "
            f"{item.get('destination_port', '-')} | {item.get('duration_ms', '-')} | "
            f"{item.get('packets', '-')} | {item.get('payload_bytes', '-')} |"
        )
    return lines


def false_alarm_section(results):
    forest = results["models"]["Random forest"]
    normal = forest["fp"] + forest["tn"]
    lines = [
        "## False alarms (normal records flagged as attacks)",
        "",
        f"False alarms: {forest['fp']} of {normal:,} normal test records "
        f"(false-alarm rate {percent(forest['false_alarm_rate'])}).",
        "",
    ]
    # Scale the upper bound by the number of normal flows on Tuesday to estimate how
    # many false alarms a similar day could produce.
    bound = forest["false_alarm_upper_95"]
    daily = results.get("source_normal_flows")
    if forest["fp"] == 0:
        lines.append(
            "Seeing no false alarms does not prove that the rate is zero. With 0 false alarms "
            f"in {normal:,} normal records, the one-sided 95% upper bound on the rate is "
            f"{percent(bound)} (the 'rule of three', about 3/n)."
        )
    else:
        lines.append(
            f"The one-sided 95% upper bound on the false-alarm rate is {percent(bound)}."
        )
    if daily and bound is not None:
        lines.append(
            f"Tuesday's full CSV contains {daily:,} normal flows, so even this small rate could "
            f"mean up to about {round(daily * bound):,} false alarms on a similar day."
        )
    lines += [
        "",
        "Every false alarm costs analyst time; many false alarms cause alert fatigue, so real "
        "alerts may be ignored.",
    ]
    if results["errors"]["false_alarms"]:
        lines += ["", *flow_table(results["errors"]["false_alarms"])]
    return lines


# Use all actual attacks as the denominator, then break down detections by type when the
# original labels are available.
def missed_section(results):
    forest = results["models"]["Random forest"]
    attacks = forest["fn"] + forest["tp"]
    errors = results["errors"]
    lines = [
        "## Missed attacks (attacks predicted as normal)",
        "",
        f"Missed attacks: {forest['fn']} of {attacks:,} attack test records "
        f"(miss rate {percent(forest['miss_rate'])}; one-sided 95% upper bound "
        f"{percent(forest['miss_upper_95'])}). With only {attacks} test attacks, each missed "
        f"attack changes recall by {percent(1 / attacks)}, so small differences in recall "
        "are not meaningful.",
    ]
    if errors["by_attack_type"]:
        per_type = []
        for name, item in errors["by_attack_type"].items():
            share = percent(item["detected"] / item["total"])
            per_type.append(f"{name} {item['detected']} of {item['total']} ({share})")
        lines += ["", "Detected by attack type: " + "; ".join(per_type) + "."]

    missed = errors["missed"]
    if missed:
        lines += ["", *flow_table(missed), ""]
        # A flow with no payload offers too little information to distinguish a
        # handshake from a reset.
        no_data = [item for item in missed if item["payload_bytes"] == 0]
        with_data = [item for item in missed if item["payload_bytes"] > 0]
        if no_data:
            if len(missed) == 1:
                start = "The missed record carried no payload"
            else:
                start = f"{len(no_data)} of the {len(missed)} missed records carried no payload"
            lines.append(
                start + ": it is only part of a connection (for example a handshake or a "
                "reset) with no login data inside. At flow level such records look the same as "
                "normal short connections, so a per-flow model cannot reliably separate them; "
                "this needs session-level information that this CSV does not contain."
            )
        if with_data:
            lines.append(
                f"{len(with_data)} missed record(s) carried data and look like ordinary "
                "logins: one failed password attempt is very similar to a normal session."
            )
        lines += [
            "",
            "A missed attack flow leaves one password-guessing attempt unflagged. Because a "
            "brute-force attack produces many flows and most are detected, the attack as a "
            "whole would still raise alerts, but some individual attempts are not shown.",
        ]
    return lines


# The port comparison uses training folds. The main table uses the held-out test set.
def port_section(results):
    check = results.get("port_check")
    lines = ["## Feature check: does the model only match the port?", ""]
    if results["top_features"]:
        top = ", ".join(
            f"{item['feature']} ({item['importance']:.3f})" for item in results["top_features"]
        )
        lines += [f"Most important features: {top}.", ""]
    if not check:
        return lines
    lines += [
        f"{check['folds']}-fold stratified cross-validation on the {check['rows']:,} training "
        "records only (the test set was not used, and nothing was tuned):",
        "",
        "| Variant | Precision | Recall | F1 | False alarms | Missed |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, scores in check["results"].items():
        lines.append(
            f"| {name} | {percent(scores['precision'])} | {percent(scores['recall'])} | "
            f"{percent(scores['f1'])} | {scores['fp']} | {scores['fn']} |"
        )
    full = check["results"][WITH_PORT]
    no_port = check["results"][WITHOUT_PORT]
    rule = check["results"][PORT_RULE]
    lines += [
        "",
        f"Without Destination Port the F1 score changes from {percent(full['f1'])} to "
        f"{percent(no_port['f1'])}. The port rule alone reaches {percent(rule['recall'])} "
        f"recall but only {percent(rule['precision'])} precision ({rule['fp']} false alarms), "
        "because normal FTP and SSH traffic also uses these ports. The forest therefore uses "
        "flow behaviour, not only the port. We keep Destination Port because it describes the "
        "service rather than identifying a host, and we list the model's dependence on it as a "
        "limitation.",
    ]
    return lines


def model_explanation(results):
    forest = results["models"]["Random forest"]
    baseline = results["models"]["Majority baseline"]
    counts = results["test_counts"]
    share = counts["attack"] / results["test_rows"]
    lines = [
        "# Model results",
        "",
        f"Both models were evaluated once on the same {results['test_rows']:,} held-out test "
        f"records ({counts['normal']:,} normal, {counts['attack']:,} attack). Attack = 1 is the "
        "positive class. No settings were tuned on the test set.",
        "",
        "| Model | Accuracy | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
        *[metric_row(name, scores) for name, scores in results["models"].items()],
        "",
        results["undefined_scores"],
        "",
        f"Accuracy alone is misleading here: the majority baseline reaches "
        f"{percent(baseline['accuracy'])} accuracy without detecting a single attack, because "
        f"only {percent(share)} of test records are attacks. Precision, recall and F1 for the "
        "attack class show the real difference between the models.",
        "",
        "## Random forest confusion matrix",
        "",
        "| Actual \\ Predicted | Normal (0) | Attack (1) |",
        "|---|---:|---:|",
        f"| Normal (0) | {forest['tn']:,} (true negative) | {forest['fp']:,} (false alarm) |",
        f"| Attack (1) | {forest['fn']:,} (missed attack) | {forest['tp']:,} (true positive) |",
        "",
        *false_alarm_section(results),
        "",
        *missed_section(results),
        "",
        *port_section(results),
        "",
        "## Preprocessing fitted on training data only",
        "",
        f"The model pipeline removes {len(results['constant_features_removed'])} features that "
        "are constant in the training set (VarianceThreshold fitted on training data only): "
        + (", ".join(results["constant_features_removed"]) or "none")
        + ".",
        "",
        "## Limitations",
        "",
        *[f"- {item}" for item in results["limitations"]],
    ]
    return lines
