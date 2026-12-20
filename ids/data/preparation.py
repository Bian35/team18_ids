import csv

import pandas as pd
from sklearn.model_selection import train_test_split

from ids.config import SEED, TEST_FRACTION
from ids.data.rules import impossible_cells, missing_cells, to_numbers

# Both attack types map to 1. Keep their original names for the per-type results.
LABELS = {"BENIGN": 0, "FTP-Patator": 1, "SSH-Patator": 1}
# Host and flow identifiers can tie a prediction to the capture environment. Destination
# port identifies the service, so we measure its effect separately.
IDENTIFIER_COLUMNS = {
    "flowid",
    "sourceip",
    "srcip",
    "destinationip",
    "dstip",
    "sourceport",
    "srcport",
    "timestamp",
    "recordid",
    "id",
}


def class_counts(labels):
    """Count normal and attack flows by binary label."""
    return {"normal": int((labels == 0).sum()), "attack": int((labels == 1).sum())}


def read_columns(source_path):
    """Read the trimmed column names, their first positions and any duplicates."""
    # Read the header before pandas adds suffixes to repeated names.
    with open(source_path, encoding="utf-8-sig", newline="") as file:
        header = next(csv.reader(file))
    positions, names, duplicate_columns = [], [], []
    for position, raw_name in enumerate(header):
        name = raw_name.strip()
        if not name:
            raise ValueError("The source CSV contains an empty column name.")
        # The Tuesday CSV contains two columns named Fwd Header Length. Keep the first.
        if name in names:
            duplicate_columns.append(name)
        else:
            positions.append(position)
            names.append(name)
    if "Label" not in names:
        raise ValueError("The training CSV needs a Label column.")
    return positions, names, duplicate_columns


def identifier_columns(names):
    """Find flow identifiers, host addresses, source ports and timestamps."""
    found = []
    for name in names:
        # Treat variants such as Source IP and source_ip as the same field.
        short_name = "".join(ch for ch in name.lower() if ch.isalnum())
        if short_name in IDENTIFIER_COLUMNS or short_name.startswith("unnamed"):
            found.append(name)
    return found


def read_and_clean(source_path):
    """Clean the Tuesday flows and return the data, removal counts and original labels.

    The source row index links each flow to its original attack type for error analysis.
    """
    positions, names, duplicate_columns = read_columns(source_path)
    # Infer each column's type across the full file.
    data = pd.read_csv(source_path, usecols=positions, low_memory=False)
    data.columns = names
    label_names = data["Label"].astype("string").str.strip()
    # Unrecognised labels become missing values and drop out during cleaning.
    labels = label_names.map(LABELS)

    removed_columns = identifier_columns(names)
    # Only traffic measurements enter the feature table.
    features = to_numbers(data.drop(columns=["Label", *removed_columns]))
    if features.empty:
        raise ValueError("No numeric feature columns were found.")

    # A single missing, non-numeric or out-of-range feature invalidates the row.
    missing_rows = missing_cells(features).any(axis=1)
    unknown_label = labels.isna().to_numpy()
    # A negative duration is numeric but physically impossible.
    impossible = impossible_cells(features)
    # Count each rejected row once, even if it fails several checks.
    usable = ~missing_rows & ~unknown_label
    impossible_rows = impossible.any(axis=1) & usable
    impossible_by_column = {
        column: int(count)
        for column, count in zip(features.columns, impossible[usable].sum(axis=0))
        if count
    }

    # Preserve source indices so each retained flow can be traced back to its label.
    keep = usable & ~impossible_rows
    clean = features.loc[keep].copy()
    clean["Label"] = labels.loc[keep].astype(int)
    valid_row_count = len(clean)

    # Remove exact duplicates before splitting to prevent overlap between sets.
    clean = clean.drop_duplicates()
    duplicates_removed = valid_row_count - len(clean)

    # Any remaining matches on features alone have conflicting binary labels. Drop the
    # whole group because the input gives no way to choose between them.
    conflicting = clean.duplicated(subset=list(features.columns), keep=False)
    conflicting_rows_removed = int(conflicting.sum())
    clean = clean.loc[~conflicting].copy()
    if clean["Label"].nunique() != 2:
        raise ValueError("The cleaned data must contain normal and attack records.")

    # Track class counts at each stage to show how cleaning changes the attack rate.
    summary = {
        "dataset": "CIC-IDS2017, Tuesday (Team 18)",
        "source_url": "https://www.unb.ca/cic/datasets/ids-2017.html",
        "source_file": source_path.name,
        "seed": SEED,
        "raw_rows": len(data),
        "raw_label_counts": {
            str(key): int(value) for key, value in label_names.value_counts().items()
        },
        "before_cleaning": class_counts(labels),
        "missing_rows_removed": int(missing_rows.sum()),
        "unknown_label_rows_removed": int((unknown_label & ~missing_rows).sum()),
        "impossible_rows_removed": int(impossible_rows.sum()),
        "impossible_by_column": impossible_by_column,
        "duplicate_rows_removed": duplicates_removed,
        "conflicting_rows_removed": conflicting_rows_removed,
        "cleaned_rows": len(clean),
        "after_cleaning": class_counts(clean["Label"]),
        "cleaned_label_counts": {
            str(key): int(value)
            for key, value in label_names.loc[clean.index].value_counts().items()
        },
        "duplicate_columns_removed": duplicate_columns,
        "identifier_columns_removed": removed_columns,
        "feature_columns": list(features.columns),
        "split_method": (
            f"{1 - TEST_FRACTION:.0%}/{TEST_FRACTION:.0%} stratified random split "
            f"with random_state={SEED}"
        ),
        "split_limitation": (
            "The supplied CSV has no session, host or timestamp fields, so related flows "
            "cannot be kept together. Similar flows from the same brute-force session can "
            "fall into both partitions, which is likely to make the test scores optimistic."
        ),
        "preprocessing": (
            "Trim column names; keep the first of two identical 'Fwd Header Length' columns; "
            "remove direct identifiers if present; map BENIGN to 0 and FTP-Patator/SSH-Patator "
            "to 1; remove records with missing, non-numeric, infinite or out-of-range values; "
            "remove records with impossible values (negative durations, counts or header "
            "lengths, ports outside 0-65535; -1 is kept in Init_Win_bytes_* because "
            "CICFlowMeter uses it for 'not observed'); remove exact duplicates and "
            "contradictory records. No imputation or scaling is used. Constant features are "
            "removed inside the model pipeline, fitted on the training set only."
        ),
    }
    return clean, summary, label_names.loc[clean.index]


def select_sample(clean, rows, seed=SEED):
    """Sample the requested number of flows in proportion to their class sizes."""
    if rows > len(clean):
        raise ValueError(
            f"Requested {rows} rows, but only {len(clean)} clean rows are available."
        )
    if rows == len(clean):
        return clean.sample(frac=1, random_state=seed)
    # An integer train_size selects the exact number of rows for the sample.
    selected, _ = train_test_split(
        clean, train_size=rows, stratify=clean["Label"], random_state=seed
    )
    return selected


def split_sample(sample, seed=SEED):
    # Stratify again for the train/test split. The CSV has no session IDs or timestamps,
    # so related flows can still fall on opposite sides of the split.
    train, test = train_test_split(
        sample, test_size=TEST_FRACTION, stratify=sample["Label"], random_state=seed
    )
    # Both classes must be present to measure false alarms and missed attacks.
    if train["Label"].nunique() != 2 or test["Label"].nunique() != 2:
        raise ValueError("Both training and test sets need both classes.")
    return train, test


def save_split(train, test, label_names, output_dir):
    """Save both splits and a separate record of source rows and original labels."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # Store source row numbers separately so the model never sees them as features.
    train.to_csv(output_dir / "train.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)
    split_rows = pd.concat(
        [
            pd.DataFrame(
                {
                    # The header puts the first data row (index 0) on line 2.
                    "source_csv_row": part.index + 2,
                    "split": name,
                    "original_label": label_names.loc[part.index].to_numpy(),
                }
            )
            for name, part in [("train", train), ("test", test)]
        ]
    )
    split_rows.to_csv(output_dir / "split_rows.csv", index=False)


def held_out_label_names(split_rows_path, test_rows):
    """Return the original test labels if the saved row count matches."""
    # Binary scores are still available when the original attack types are missing.
    if not split_rows_path.is_file():
        return None
    split_rows = pd.read_csv(split_rows_path)
    if "original_label" not in split_rows:
        return None
    names = split_rows.loc[split_rows["split"] == "test", "original_label"]
    # The mapping follows the saved test file's row order.
    if len(names) != test_rows:
        return None
    return names.reset_index(drop=True)
