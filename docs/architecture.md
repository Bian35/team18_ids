# Architecture

The project is split into four layers: data, machine learning, web and reporting.
The Python scripts in the project root are thin commands; the work happens in the
`ids` package.

## Modules

```text
team18_ids/
├── app.py                  start the local dashboard (127.0.0.1, debug off)
├── train.py                prepare data, train, evaluate, write all outputs
├── evaluate.py             re-evaluate the saved models on the saved test set
├── run_tests.py            run pytest and write reports/test_results.md
└── ids/
    ├── config.py           paths, seed, sample size, the fixed demo files
    ├── formatting.py       percent and thousands formatting
    ├── workflows.py        the order of the training and evaluation steps
    ├── data/
    │   ├── rules.py        value rules shared by cleaning and input checks
    │   ├── preparation.py  read, clean, sample, split and save the data
    │   ├── validation.py   check prediction/test files and explain errors
    │   └── demo.py         write the demo input, its answers and invalid examples
    ├── ml/
    │   ├── training.py     baseline, Random Forest pipeline, port check (CV)
    │   ├── evaluation.py   metrics, confusion matrix, error analysis
    │   ├── prediction.py   predict a demo file and build counts and alerts
    │   └── storage.py      save and load the model bundle
    ├── web/
    │   ├── __init__.py     create the Flask app, load the model, security headers
    │   ├── views.py        dashboard page, JSON predictions, CSV export
    │   ├── templates/      base page, dashboard, icons
    │   └── static/         CSS and a small JavaScript file
    └── reporting/
        ├── data_summary.py data counts and package versions
        ├── evaluation.py   metrics.json and model_results.md
        └── tests.py        test_results.md (R1–R4 first, then all tests)
```

## Dependency direction

```mermaid
flowchart TD
    A[train.py / evaluate.py] --> B[workflows]
    B --> C[data: preparation, validation, demo]
    B --> D[ml: training, evaluation]
    B --> E[reporting]
    F[app.py] --> G[web: views]
    G --> H[ml: prediction]
    H --> I[data: validation]
    C --> R[data: rules]
    I --> R
```

The data and ML modules never import the web modules. The reporting layer only receives
finished result dictionaries and writes files. `rules.py` is used by both cleaning and
input validation, so training data and dashboard inputs follow the same rules.

## Training flow (`train.py`)

1. `preparation.read_and_clean` reads the Tuesday CSV, maps labels to 0/1 and removes
   missing, impossible, duplicate and contradictory records.
2. `select_sample` takes a stratified 20,000-record subset; `split_sample` makes the
   80/20 stratified split with seed 42.
3. `training.train_models` fits the baseline and the Random Forest pipeline on the
   training set only (the pipeline's `VarianceThreshold` step also learns from the
   training set only). `port_dependence_check` runs 5-fold cross-validation on the
   training set.
4. `evaluation.evaluate_models` evaluates both models once on the test set.
5. The reporting modules write `reports/`; `demo.py` writes `data/demo/`.

## Dashboard flow (`app.py`)

`create_app` loads the model and saved metrics once. Opening the page and choosing
a file do not run the model. The browser shows the pending filename and hides the
previous analysis until the operator clicks **Analyse file**.

The form posts either a preset key or one CSV to `/analyse`. The local server accepts
requests up to 128 KiB, rejects remote and cross-origin submissions, and matches
uploaded bytes against `config.DEMO_FILES`. It never uses the supplied filename as
a path. The matched key also identifies the file for CSV export.

`prediction.predict_file` passes the preset path or uploaded bytes to the same CSV
reader and value checks in `validation.py`. A valid file produces counts, alerts
and predictions. An invalid CSV produces HTTP 400 with an explanation and no counts.
The saved evaluation stays visible in both cases.
