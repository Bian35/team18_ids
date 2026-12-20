import importlib.metadata
import json
import platform
from datetime import datetime, timezone

from ids.data.rules import rule_text


def write_data_summary(summary, output_dir):
    """Write cleaning counts and class distributions to JSON and Markdown."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # Both formats use the same counts for each stage of data preparation.
    (output_dir / "data_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8", newline="\n"
    )
    raw = summary["raw_label_counts"]
    cleaned = summary["cleaned_label_counts"]
    lines = [
        "# Data preparation",
        "",
        f"Dataset: {summary['dataset']}",
        f"Source file: {summary['source_file']} ({summary['source_url']})",
        "",
        "## Class counts (0 = normal, 1 = attack)",
        "",
        "| Stage | Normal (0) | Attack (1) | Total |",
        "|---|---:|---:|---:|",
    ]
    # Track each class through cleaning, sampling and splitting.
    stages = [
        ("Before cleaning", "before_cleaning"),
        ("After cleaning", "after_cleaning"),
        ("Selected subset", "selected"),
        ("Training set (80%)", "train"),
        ("Test set (20%)", "test"),
    ]
    for title, key in stages:
        counts = summary[key]
        lines.append(
            f"| {title} | {counts['normal']:,} | {counts['attack']:,} | "
            f"{sum(counts.values()):,} |"
        )
    label_changes = []
    for name in raw:
        label_changes.append(f"{name} {raw[name]:,} → {cleaned.get(name, 0):,}")
    impossible_columns = []
    for column, count in summary["impossible_by_column"].items():
        impossible_columns.append(f"{column}: {count:,}")
    test_types = []
    for name, count in summary["test_label_counts"].items():
        test_types.append(f"{name} {count:,}")
    test_types = ", ".join(test_types)
    duplicate_columns = ", ".join(summary["duplicate_columns_removed"]) or "none"
    identifiers = ", ".join(summary["identifier_columns_removed"]) or "none present in this CSV"

    lines += [
        "",
        "Original labels (before → after cleaning): " + ", ".join(label_changes) + ".",
        "",
        "## Cleaning steps",
        "",
        f"1. Missing, non-numeric or infinite values: "
        f"{summary['missing_rows_removed']:,} rows removed.",
        f"2. Impossible values: {summary['impossible_rows_removed']:,} rows removed "
        f"({', '.join(impossible_columns) or 'none'}).",
        f"3. Exact duplicate rows: {summary['duplicate_rows_removed']:,} removed.",
        f"4. Contradictory rows (same features, different labels): "
        f"{summary['conflicting_rows_removed']:,} removed.",
        f"5. Duplicate column removed: {duplicate_columns}.",
        f"6. Direct identifier columns removed: {identifiers}.",
        "",
        "Value rules used for cleaning and for dashboard input checks:",
        "",
        f"- Destination Port: {rule_text('Destination Port')}.",
        f"- Init_Win_bytes_forward / Init_Win_bytes_backward: {rule_text('Init_Win_bytes_forward')}.",
        f"- Every other feature: {rule_text('Flow Duration')}.",
        "",
        summary["preprocessing"],
        "",
        "## Split",
        "",
        summary["split_method"] + ".",
        summary["split_limitation"],
        "",
        f"Test set by original label: {test_types}.",
        "",
        "The subset keeps the class proportions of the cleaned data. "
        "Source CSV row numbers and original label names for every selected record are saved in "
        "data/prepared/split_rows.csv; they are never model features.",
    ]
    text = "\n".join(lines) + "\n"
    (output_dir / "data_summary.md").write_text(text, encoding="utf-8", newline="\n")


def write_versions(output_dir):
    # Record the dependency versions and training time alongside the experiment results.
    packages = ["pandas", "numpy", "scikit-learn", "scipy", "Flask", "joblib", "pytest"]
    versions = {name: importlib.metadata.version(name) for name in packages}
    versions["Python"] = platform.python_version()
    versions["platform"] = platform.platform()
    versions["trained_at_utc"] = datetime.now(timezone.utc).isoformat()
    (output_dir / "versions.json").write_text(
        json.dumps(versions, indent=2), encoding="utf-8", newline="\n"
    )
