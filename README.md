# Network intrusion detection with CIC-IDS2017

**SCC.252 Secure Cyber Systems · Team 18**

A Random Forest classifies each recorded network flow as normal (0) or an attack (1).
The local Flask dashboard lists flagged records and shows how the classifier performed
on a separate, labelled test set.

| Starting point | How to run the project |
| --- | --- |
| GitHub repository | Install the dependencies, train on the Tuesday CSV, then start the dashboard. |
| Coursework ZIP | Install the dependencies and start the dashboard. The ZIP includes the trained model, prepared data and results. |

## 1. Set up Python

Run the commands from the project root, which contains `train.py` and `app.py`.
The project was tested on Windows 11 with Python 3.12.10. The package versions are
pinned in [requirements.txt](requirements.txt), including scikit-learn 1.9.1,
pandas 3.1.2 and Flask 3.1.3.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If activation is unavailable, run `py -3.12 -m venv .venv` and use
`.\.venv\Scripts\python.exe` in place of `python` for installation and all commands below.

**macOS or Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 2. Train from the Tuesday CSV

Skip to [the dashboard](#3-run-the-dashboard) if you are using the coursework ZIP
with the saved model.

Use the supplied `Tuesday-WorkingHours.pcap_ISCX.csv` from the MachineLearningCSV
release of [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html).
The command below assumes the CSV sits one directory above the project root.
For another location, replace the quoted path with the path to the file.

```bash
python train.py --source "../Tuesday-WorkingHours.pcap_ISCX.csv"
```

The script prepares the data, trains both models, evaluates them and creates the
demo files. The default run uses seed 42 for sampling, splitting and model fitting.

| Stage | Normal | Attack | Total |
| --- | ---: | ---: | ---: |
| Tuesday CSV | 432,074 | 13,835 | 445,909 |
| After cleaning | 411,968 | 9,144 | 421,112 |
| Stratified sample | 19,566 | 434 | 20,000 |
| Training | 15,653 | 347 | 16,000 |
| Held-out test | 3,913 | 87 | 4,000 |

The data reader keeps the first of the two `Fwd Header Length` columns and maps
`BENIGN` to 0 and both `FTP-Patator` and `SSH-Patator` to 1. Cleaning removes 264
rows with unusable values, 515 with impossible measurements and 24,018 duplicates.
The original row numbers and attack types are saved in `data/prepared/split_rows.csv`.

The pipeline learns which of the 77 input features are constant from the training
rows. It retains 67 features for the 100-tree forest. A five-fold comparison on
the training set measures how much the destination port contributes to detection.

Use `--rows` to select between 5,000 and 20,000 flows before the 80/20 split.
The results shown here use the default 20,000. Restart Flask after retraining
so it loads the new model and metrics.

## 3. Run the dashboard

```bash
python app.py
```

Open <http://127.0.0.1:5000>. If port 5000 is in use, run `python app.py --port 5001`
and open <http://127.0.0.1:5001>. Stop the server with `Ctrl+C`.

1. Choose **Tuesday demo** or select **Upload CSV** and open `data/demo/demo.csv`.
2. Click **Analyse file**. The summary shows 100 records, 75 predicted normal and
   25 flagged. The alert table lists the 25 flagged record numbers.
3. Search for a record number or click **Export predictions** to save all 100 predictions.
4. Choose an invalid example and click **Analyse file** again. The error replaces
   the previous predictions.

| File in `data/demo/` | Expected result |
| --- | --- |
| `demo.csv` | 100 predictions and 25 alerts |
| `demo_missing_column.csv` | Missing column `Destination Port` |
| `demo_invalid_value.csv` | Record 1 contains text in `Destination Port` |
| `demo_impossible_value.csv` | Record 2 contains −5 in `Total Fwd Packets` |

The app runs on the loopback interface with debugging off. It reads prerecorded
flows locally. The file picker accepts copies of the four examples above after
the server matches their contents byte for byte. The labels in `demo_expected.csv`
stay separate from the prediction inputs.

The demo draws 75 normal flows and 25 attacks from the held-out set so that the
alert table has examples to explore. The **Model evaluation** section always
shows the results for all 4,000 test flows.

## 4. Evaluate the saved models

```bash
python evaluate.py
```

Both models use `data/prepared/test.csv` with attack as the positive class.
The command writes `reports/metrics.json` and `reports/model_results.md`.

| Model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Majority baseline | 97.82% | N/A | 0.00% | 0.00% |
| Random Forest | 99.98% | 100.00% | 98.85% | 99.42% |

The baseline calls every flow normal, so its precision is undefined.
The forest detected 86 of the 87 attacks, missed one SSH flow and raised
no false alarms among 3,913 normal flows.

These scores describe Tuesday's FTP and SSH traffic. The CSV lacks session IDs,
host addresses and timestamps, so related flows from one attack may appear in
both partitions. Results on another day or network may differ.

To score another labelled file, run `python evaluate.py --test other.csv`.
The command prints those scores in the terminal and preserves the saved results.
It checks for overlap with the saved training records.

## 5. Run the tests

```bash
python run_tests.py
```

With the trained model and prepared data in place, pytest runs 42 tests.
The five integration tests use the model saved by `train.py`.
The test report in `reports/test_results.md` records the expected and observed
results for each case.

| Requirement | Example | Where to find it |
| --- | --- | --- |
| R1 · Valid input | Three flows produce three predictions. | [Prediction tests](tests/unit/test_prediction.py) |
| R2 · Invalid input | A missing column or invalid cell produces a specific error. | [Dashboard tests](tests/web/test_dashboard.py) |
| R3 · Binary output | The known example gives `[0, 1, 1]`. | [Prediction tests](tests/unit/test_prediction.py) |
| R4 · Dashboard results | The example shows one normal record and alerts for records 2 and 3. | [Dashboard tests](tests/web/test_dashboard.py) |

[Integration tests](tests/integration/test_saved_model.py) compare the dashboard
with direct model predictions and check the saved split and metrics.

## Project files

| Path | Purpose |
| --- | --- |
| [Architecture](docs/architecture.md) | Data flow from the CSV to the classifier and dashboard |
| [ids/data](ids/data/) | Cleaning, stratified sampling, splitting and input validation |
| [ids/ml](ids/ml/) | Training, model storage, evaluation and prediction |
| [ids/web](ids/web/) | Flask routes, templates, styles and JavaScript |
| [ids/reporting](ids/reporting/) | Data summaries, model results and test reports |
| [ids/workflows.py](ids/workflows.py) | Training and evaluation workflows |
| `data/prepared/`, `data/demo/` | Generated splits, source row mapping and demo inputs |
| `models/`, `reports/` | Fitted models, evaluation results and package versions |

The coursework ZIP also includes the team's browser checks and AI use declaration.
To build it, place the team's `AI_USE.md` in the project root and
`browser_checks.md` in `reports/` after training and testing. Run
`python make_zip.py` to create `dist/team18_ids.zip`. Keep the original Tuesday
CSV outside the project because the packaging script includes the data directory.

## References

- Canadian Institute for Cybersecurity, [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html).
  I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani, “Toward Generating a New Intrusion
  Detection Dataset and Intrusion Traffic Characterization”, ICISSP 2018.
- scikit-learn, [Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
  and [Model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html).
- Flask, [Security considerations](https://flask.palletsprojects.com/en/stable/web-security/).
