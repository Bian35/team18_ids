import pandas as pd

from ids.data.preparation import read_and_clean, select_sample, split_sample


def test_cleaning_known_example(tmp_path, record_case):
    # Dropping identifiers makes rows a and b identical. Rows f and g have the same
    # features but conflicting labels.
    # Row e has a missing value, h a negative duration and i an invalid window.
    source = tmp_path / "small_source.csv"
    source.write_text(
        "Flow ID,Source IP, Flow Duration, Flow Duration,Total Fwd Packets,"
        "Init_Win_bytes_forward, Label\n"
        "a,host-a,1,1,5,-1,BENIGN\n"
        "b,host-b,1,1,5,-1,BENIGN\n"
        "c,host-c,2,2,20,8192,FTP-Patator\n"
        "d,host-d,3,3,30,29200,SSH-Patator\n"
        "e,host-e,,4,7,0,BENIGN\n"
        "f,host-f,4,4,40,0,BENIGN\n"
        "g,host-g,4,4,40,0,FTP-Patator\n"
        "h,host-h,-3,-3,6,0,BENIGN\n"
        "i,host-i,5,5,6,-2,BENIGN\n",
        encoding="utf-8",
    )
    clean, summary, label_names = read_and_clean(source)
    actual = {
        "rows": len(clean),
        "missing": summary["missing_rows_removed"],
        "impossible": summary["impossible_rows_removed"],
        "duplicates": summary["duplicate_rows_removed"],
        "conflicts": summary["conflicting_rows_removed"],
        "normal": summary["after_cleaning"]["normal"],
        "attack": summary["after_cleaning"]["attack"],
    }
    record_case(
        "3 clean rows (1 normal, 2 attack); remove 1 missing, 2 impossible, "
        "1 duplicate and 2 contradictory rows; keep window -1",
        actual,
    )
    assert actual == {
        "rows": 3,
        "missing": 1,
        "impossible": 2,
        "duplicates": 1,
        "conflicts": 2,
        "normal": 1,
        "attack": 2,
    }
    assert summary["impossible_by_column"] == {
        "Flow Duration": 1,
        "Init_Win_bytes_forward": 1,
    }
    # Keep the column order, the -1 window marker and the original attack types.
    assert list(clean.columns) == [
        "Flow Duration",
        "Total Fwd Packets",
        "Init_Win_bytes_forward",
        "Label",
    ]
    assert clean["Init_Win_bytes_forward"].tolist() == [-1, 8192, 29200]
    assert label_names.tolist() == ["BENIGN", "FTP-Patator", "SSH-Patator"]
    assert summary["identifier_columns_removed"] == ["Flow ID", "Source IP"]
    assert summary["duplicate_columns_removed"] == ["Flow Duration"]


def test_split_is_repeatable_and_disjoint(record_case):
    # Sample 50 of the 100 rows, then split them 80/20. Both sets should contain both
    # classes and share no records.
    data = pd.DataFrame({"Feature": range(100), "Label": [0] * 80 + [1] * 20})
    sample_a = select_sample(data, 50)
    sample_b = select_sample(data, 50)
    train, test = split_sample(sample_a)
    record_case(
        "Same seed gives the same sample; 40 train / 10 test, disjoint, both classes in each",
        {
            "same_sample": sample_a.equals(sample_b),
            "train": len(train),
            "test": len(test),
            "overlap": len(set(train.index) & set(test.index)),
        },
    )
    pd.testing.assert_frame_equal(sample_a, sample_b)
    assert len(train) == 40 and len(test) == 10
    assert set(train.index).isdisjoint(test.index)
    assert set(train["Label"]) == set(test["Label"]) == {0, 1}
