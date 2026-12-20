from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from ids.config import SEED
from ids.ml.evaluation import scores_from_predictions

# Both normal and attack flows can use the same service port.
PORT_COLUMN = "Destination Port"
# The Tuesday attacks target FTP on port 21 and SSH on port 22.
ATTACKED_SERVICE_PORTS = (21, 22)

# These labels identify the three comparisons in the evaluation report.
WITH_PORT = "Random forest, all features"
WITHOUT_PORT = "Random forest, without Destination Port"
PORT_RULE = "Port rule: flag every flow to port 21 or 22"


def make_classifier():
    """Build a pipeline that removes constant features before fitting the forest."""
    # Keeping the selector in the pipeline lets each training fold learn its own set of
    # columns. Prediction reuses that selection.
    return Pipeline(
        [
            # A feature with zero variance cannot split the training samples.
            ("drop_constant", VarianceThreshold(threshold=0.0)),
            (
                "forest",
                # Each tree samples rows with replacement and considers a random subset
                # of features at each split. Predictions use the mean class
                # probabilities across trees.
                RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
            ),
        ]
    )


# Trees can learn interactions between measurements such as packet count and duration.
def train_models(train):
    """Fit the majority baseline and the random forest on the same training set."""
    # Use the binary label as the training target.
    features = train.drop(columns="Label")
    labels = train["Label"]
    # The baseline always predicts the most frequent training class. Its accuracy shows
    # how much the class imbalance alone can explain.
    baseline = DummyClassifier(strategy="most_frequent").fit(features, labels)
    # Each feature has its own split thresholds, so scaling is unnecessary.
    classifier = make_classifier().fit(features, labels)
    # The selector's mask follows the original column order.
    kept = classifier.named_steps["drop_constant"].get_support()
    names = list(features.columns)
    # The dashboard aligns all input columns before the selector runs.
    return {
        "baseline": baseline,
        "classifier": classifier,
        "feature_names": names,
        "constant_features_removed": [n for n, k in zip(names, kept) if not k],
    }


def port_dependence_check(train, folds=5):
    """Measure how much the forest relies on the destination port.

    Compare two forests and a port-only rule on the training data. Both forests use the
    same stratified folds, leaving the test set for final evaluation.
    """
    features = train.drop(columns="Label")
    labels = train["Label"].to_numpy()
    # Use the same stratified folds for both forests.
    folds_splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)

    # Each prediction comes from a pipeline fitted on the other folds. Pool the
    # predictions in their original row order to compute one F1 score.
    with_port = cross_val_predict(
        make_classifier(), features, labels, cv=folds_splitter
    )
    # Remove only the destination port so the comparison isolates its contribution.
    without_port = cross_val_predict(
        make_classifier(), features.drop(columns=PORT_COLUMN), labels, cv=folds_splitter
    )
    # The port-only rule flags all traffic to the two targeted services, including
    # legitimate connections.
    port_rule = features[PORT_COLUMN].isin(ATTACKED_SERVICE_PORTS).astype(int)

    # Score the two forests and the port rule on the same training rows.
    return {
        "folds": folds,
        "rows": len(train),
        "results": {
            WITH_PORT: scores_from_predictions(labels, with_port),
            WITHOUT_PORT: scores_from_predictions(labels, without_port),
            PORT_RULE: scores_from_predictions(labels, port_rule),
        },
    }
