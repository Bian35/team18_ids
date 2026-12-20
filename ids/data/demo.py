import pandas as pd

from ids.config import SEED


def write_demo_files(test, label_names, output_dir):
    """Create unlabelled demo flows, a matching answer key and three invalid CSVs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # Keep the original attack names aligned with the test rows through the shuffle.
    names = pd.Series(label_names.to_numpy(), index=test.index)
    # Including 25 attacks in 100 flows makes alerts easy to see. Attacks account for
    # about 2.2% of the full test set.
    normal = test[test["Label"] == 0].head(75)
    attack = test[test["Label"] == 1].head(25)
    # A fixed shuffle gives each flow the same record number on every run.
    demo = pd.concat([normal, attack]).sample(frac=1, random_state=SEED)
    # Only the feature columns go to the dashboard.
    inputs = demo.drop(columns="Label").reset_index(drop=True)
    inputs.to_csv(output_dir / "demo.csv", index=False)

    # Number the answers in the same order as the exported predictions, starting at 1.
    answers = pd.DataFrame(
        {
            "record": range(1, len(demo) + 1),
            "Label": demo["Label"].to_numpy(),
            "original_label": names.loc[demo.index].to_numpy(),
        }
    )
    answers.to_csv(output_dir / "demo_expected.csv", index=False)

    # Each invalid file isolates one error. The first omits Destination Port.
    missing_column = inputs.head(3).drop(columns=inputs.columns[0])
    missing_column.to_csv(output_dir / "demo_missing_column.csv", index=False)

    # The object dtype lets the first port value hold text.
    invalid_value = inputs.head(3).astype(object)
    invalid_value.iloc[0, 0] = "not-a-number"
    invalid_value.to_csv(output_dir / "demo_invalid_value.csv", index=False)

    # Record 2 has a numeric packet count that falls below the valid range.
    impossible_value = inputs.head(3).astype(object)
    impossible_value.loc[1, "Total Fwd Packets"] = -5
    impossible_value.to_csv(output_dir / "demo_impossible_value.csv", index=False)
