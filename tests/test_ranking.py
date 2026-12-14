"""Probabilities of the cross-validation, ranking scores and the group bootstrap"""

import json

import numpy as np
import pandas as pd
import pytest
from conftest import BANDS, CLASSES, run_cli

from point_eo import evaluate_predictions, group_bootstrap, ranking_scores, training
from point_eo.evaluation import cv_predictions

BAND_COLUMNS = [f"band{i}" for i in range(BANDS)]
CLASS_NAMES = [str(c) for c in CLASSES]


def table_xy(training_table):
    group = np.arange(len(training_table)) // 20
    return training_table.assign(
        x=500_000 + 1000 * (group % 5) + np.arange(len(group)) % 7,
        y=7_500_000 + 1000 * (group // 5) + np.arange(len(group)) % 5,
    )


def cross_validation(table, **kwargs):
    X = table[BAND_COLUMNS].to_numpy()
    y = table["target"].astype(str).to_numpy()
    model = training.build_random_forest(n_estimators=10, random_state=0)
    return training.cross_validate(model, X, y, random_state=0, **kwargs), y


def test_folds_keep_their_probabilities(training_table):
    cv, y = cross_validation(training_table, n_splits=3)

    assert cv.proba.shape == (len(y), len(CLASSES))
    np.testing.assert_allclose(cv.proba.sum(axis=1), 1)
    # predictions are the most probable class, as the model's own predict gives
    assert list(cv.y_pred) == list(np.array(cv.classes)[cv.proba.argmax(axis=1)])
    assert sorted(cv.test_index) == list(range(len(y)))
    assert list(cv.y_true) == list(y[cv.test_index])


def test_a_class_missing_from_the_training_rows_gets_probability_zero(training_table):
    # All the rows of one class are in one group, so one fold trains without it
    y = training_table["target"].astype(str).to_numpy()
    groups = np.where(y == CLASS_NAMES[0], 0, 1 + np.arange(len(y)) % 8)

    cv, _ = cross_validation(training_table, n_splits=3, groups=groups)

    test_without = [f for f in cv.folds if CLASS_NAMES[0] not in f.y_true]
    assert test_without  # the folds that do not test the class trained on it
    tested = next(f for f in cv.folds if CLASS_NAMES[0] in f.y_true)
    np.testing.assert_array_equal(tested.proba[:, 0], 0)
    np.testing.assert_allclose(tested.proba.sum(axis=1), 1)
    assert CLASS_NAMES[0] not in set(tested.y_pred)


def test_cv_predictions_table(training_table):
    table = table_xy(training_table)
    cv, _ = cross_validation(table, n_splits=3)

    result = cv_predictions(cv, table[["x", "y"]])

    assert list(result.columns) == [
        "y_true",
        "y_pred",
        *(f"proba_{c}" for c in CLASS_NAMES),
        "fold",
        "row",
        "x",
        "y",
    ]
    assert sorted(result["row"]) == list(range(len(table)))
    np.testing.assert_array_equal(result["x"], table["x"].to_numpy()[result["row"]])
    assert set(result["fold"]) == {0, 1, 2}


def test_analysis_writes_the_probabilities_and_ranking_scores(tmp_path, training_table):
    table = table_xy(training_table)
    csv = tmp_path / "table.csv"
    table.to_csv(csv, index=False)

    run_cli(
        "analysis", "--input", csv, "--out_folder", tmp_path / "run",
        "--out_prefix", "run", "--n_estimators", 10, "--n_splits", 3,
        "--target", "target", "--features", "*",
        "--cv", "spatial_blocks", "--block_size", 1000,
        "--no_permutation_importance",
    )  # fmt: skip

    (folder,) = (tmp_path / "run").iterdir()
    predictions = pd.read_csv(folder / "predictions.csv", dtype={"y_true": str})
    assert list(predictions.columns)[:2] == ["y_true", "y_pred"]
    assert {f"proba_{c}" for c in CLASS_NAMES} <= set(predictions.columns)
    assert {"fold", "row", "x", "y"} <= set(predictions.columns)
    assert len(predictions) == len(table)
    metrics = json.loads((folder / "metrics.json").read_text())
    for name in CLASS_NAMES:
        scores = metrics["per_class"][name]
        assert 0 < scores["average_precision"] <= 1
        assert 0 <= scores["roc_auc"] <= 1
        assert scores["prevalence"] == pytest.approx(scores["support"] / len(table))
    # The ranking scores are those of the saved probabilities
    again = ranking_scores(
        predictions["y_true"], predictions[[f"proba_{c}" for c in CLASS_NAMES]],
        CLASS_NAMES,
    )  # fmt: skip
    for name in CLASS_NAMES:
        saved = {k: metrics["per_class"][name][k] for k in again[name]}
        assert again[name] == pytest.approx(saved)


# ranking_scores


def test_a_perfect_ranking():
    y = ["a", "b", "a", "b"]
    proba = [[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.4, 0.6]]

    result = ranking_scores(y, proba, ["a", "b"])

    assert result["a"] == {"prevalence": 0.5, "average_precision": 1.0, "roc_auc": 1.0}
    assert result["b"]["roc_auc"] == 1.0


def test_a_reversed_ranking_has_auc_zero():
    result = ranking_scores(["a", "b"], [[0.1, 0.9], [0.9, 0.1]], ["a", "b"])

    assert result["a"]["roc_auc"] == 0.0


def test_scores_of_a_class_without_samples_are_none():
    result = ranking_scores(["a", "a"], [[0.9, 0.1], [0.8, 0.2]], ["a", "b"])

    assert result["b"] == {
        "prevalence": 0.0,
        "average_precision": None,
        "roc_auc": None,
    }
    # also when it has only samples
    assert ranking_scores(["a", "a"], [[1.0], [1.0]], ["a"])["a"]["roc_auc"] is None


def test_wrong_shape_of_proba_raises():
    with pytest.raises(ValueError, match="shape"):
        ranking_scores(["a", "b"], [[0.5], [0.5]], ["a", "b"])


def test_numeric_labels_are_compared_as_strings():
    result = ranking_scores([1, 2], [[0.9, 0.1], [0.1, 0.9]], [1, 2])

    assert result["1"]["roc_auc"] == 1.0


def test_evaluate_predictions_with_probabilities():
    y_true = ["a", "b", "a", "c"]
    proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.5, 0.5]])

    result = evaluate_predictions(y_true, ["a", "b", "a", "a"], ["a", "b"], proba=proba)

    assert result["classes"] == ["a", "b", "c"]  # c is not in the model
    assert result["per_class"]["a"]["roc_auc"] is not None
    assert "roc_auc" not in result["per_class"]["c"]
    assert (
        "roc_auc"
        not in evaluate_predictions(y_true, y_true, ["a", "b", "c"])["per_class"]["a"]
    )


def test_probabilities_need_the_classes():
    with pytest.raises(ValueError, match="classes"):
        evaluate_predictions(["a"], ["a"], proba=[[1.0]])


# group_bootstrap


def test_bootstrap_of_a_mean_by_group():
    values = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    groups = np.array([1, 1, 2, 2, 3, 3])

    result = group_bootstrap(groups, lambda i: values[i].mean(), n_boot=500, seed=1)

    assert result["estimate"] == pytest.approx(4 / 6)
    assert result["n_groups"] == 3
    assert 0 <= result["low"] <= result["estimate"] <= result["high"] <= 1
    assert result["high"] - result["low"] > 0.3  # three groups: wide
    assert result["n_boot"] == 500
    assert result["confidence"] == 0.95


def test_bootstrap_resamples_groups_not_samples():
    # Every group has one value, so a mean of 1 or 0 is only possible when the
    # same group is drawn every time: with 4 groups of 25 samples it is rare
    values = np.repeat([0.0, 1.0, 0.0, 1.0], 25)
    groups = np.repeat(np.arange(4), 25)
    sizes = []

    def statistic(index):
        sizes.append(len(index))
        return values[index].mean()

    group_bootstrap(groups, statistic, n_boot=50)

    assert set(sizes[:-1]) == {100}


def test_bootstrap_is_reproducible_and_depends_on_the_seed():
    values = np.arange(20.0)
    groups = np.arange(20) // 2

    def run(seed):
        return group_bootstrap(groups, lambda i: values[i].mean(), seed=seed)

    assert run(3) == run(3)
    assert run(3) != run(4)


def test_bootstrap_leaves_undefined_resamples_out():
    positive = np.array([True, False, False, False])
    groups = np.array([0, 1, 2, 3])

    def recall(index):
        return 1.0 if positive[index].any() else np.nan

    result = group_bootstrap(groups, recall, n_boot=200)

    assert 0 < result["n_boot"] < 200
    assert result["low"] == result["high"] == 1.0


def test_bootstrap_of_nothing_defined_is_nan():
    result = group_bootstrap([0, 1], lambda i: np.nan, n_boot=10)

    assert np.isnan(result["low"]) and result["n_boot"] == 0
