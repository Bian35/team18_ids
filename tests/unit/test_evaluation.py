import pandas as pd
from sklearn.dummy import DummyClassifier

from ids.ml.evaluation import model_scores, upper_bound
from ids.ml.training import train_models


def test_majority_baseline_undefined_precision(record_case):
    # Predicting normal for all four records gives 75% accuracy, undefined precision and
    # zero recall and F1.
    features = pd.DataFrame({"feature": [1, 2, 3, 4]})
    labels = pd.Series([0, 0, 0, 1])
    baseline = DummyClassifier(strategy="most_frequent").fit(features, labels)
    scores, _ = model_scores(baseline, features, labels)
    record_case(
        "Accuracy 0.75; precision undefined (0/0); recall and F1 are 0",
        {key: scores[key] for key in ["accuracy", "precision", "recall", "f1"]},
    )
    assert scores["accuracy"] == 0.75
    assert scores["precision"] is None
    assert scores["recall"] == scores["f1"] == 0


def test_zero_false_alarm_upper_bound(record_case):
    # With no events in 3,000 trials, the 95% upper bound is close to 3/3,000.
    bound = upper_bound(0, 3000)
    record_case("0 events in 3,000 gives a 95% upper bound close to 3/3000 = 0.1%", bound)
    assert 0.00099 < bound < 0.00101


def test_preprocessing_is_fitted_on_training_data_only(record_case):
    # The Unused feature is constant during training but varies in the test set.
    train = pd.DataFrame(
        {
            "Useful": [1, 2, 3, 10, 11, 12],
            "Unused": [0, 0, 0, 0, 0, 0],
            "Label": [0, 0, 0, 1, 1, 1],
        }
    )
    test = pd.DataFrame({"Useful": [2, 11], "Unused": [5, 9]})
    # The fitted selector should still discard Unused when its test values differ.
    bundle = train_models(train)
    predicted = bundle["classifier"].predict(test).tolist()
    record_case(
        "Constant column found from training data only and removed; predictions [0, 1]",
        {"removed": bundle["constant_features_removed"], "predicted": predicted},
    )
    assert bundle["constant_features_removed"] == ["Unused"]
    assert predicted == [0, 1]
    assert bundle["baseline"].predict(test).tolist() == [0, 0]
