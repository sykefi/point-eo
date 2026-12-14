import json

import numpy as np
import pandas as pd
import pytest
from conftest import CLASSES, CSV_ARGS, run_cli

from point_eo.model import load_model

NAMES = dict(zip(CLASSES, ["water", "birch forest", "mire"], strict=True))


def run_dir(out_folder):
    (folder,) = out_folder.iterdir()
    return folder


def analysis(table, tmp_path, *extra, name="run"):
    """Returns the fitted classifier of the model bundle"""
    csv = tmp_path / "table.csv"
    table.to_csv(csv, index=False)
    out_folder = tmp_path / name
    run_cli(
        "analysis",
        "--input",
        csv,
        "--out_prefix",
        name,
        "--out_folder",
        out_folder,
        "--n_estimators",
        10,
        *CSV_ARGS,
        *extra,
    )
    return load_model(run_dir(out_folder) / "model.pkl")[0].estimator


def test_label_map_matches_model(tmp_path, training_table):
    model = analysis(training_table, tmp_path)

    label_map = run_dir(tmp_path / "run") / "label_map.txt"
    assert label_map.read_text().splitlines() == [str(c) for c in model.classes_]


def test_random_seed_gives_same_model(tmp_path, training_table):
    X = training_table.iloc[:, 1:].to_numpy()

    first = analysis(training_table, tmp_path, "--random_seed", 3, name="first")
    second = analysis(training_table, tmp_path, "--random_seed", 3, name="second")

    np.testing.assert_array_equal(first.predict_proba(X), second.predict_proba(X))


def test_string_labels(tmp_path, training_table):
    table = training_table.assign(target=training_table["target"].map(NAMES))

    model = analysis(table, tmp_path)

    assert list(model.classes_) == sorted(NAMES.values())
    predictions = run_dir(tmp_path / "run") / "predictions.csv"
    assert set(pd.read_csv(predictions)["y_true"]) == set(NAMES.values())


def test_numeric_labels_become_strings(tmp_path, training_table):
    model = analysis(training_table, tmp_path)

    assert list(model.classes_) == [str(c) for c in CLASSES]


def test_no_permutation_importance(tmp_path, training_table):
    analysis(training_table, tmp_path, "--no_permutation_importance")

    assert not list(run_dir(tmp_path / "run").glob("permutation_importance*"))


def test_single_split(tmp_path, training_table):
    analysis(training_table, tmp_path, "--n_splits", 1)

    predictions = run_dir(tmp_path / "run") / "predictions.csv"
    assert len(pd.read_csv(predictions)) == len(training_table) // 5


def test_two_features(tmp_path, training_table):
    analysis(training_table[["target", "band0", "band1"]], tmp_path)

    assert (run_dir(tmp_path / "run") / "permutation_importance.png").exists()


def test_run_folder(tmp_path, training_table):
    analysis(training_table, tmp_path, "--save_permutation_importance")

    folder = run_dir(tmp_path / "run")
    assert folder.name.startswith("run__table__")
    assert sorted(path.name for path in folder.iterdir()) == [
        "confusion.png",
        "label_map.txt",
        "metrics.json",
        "metrics.png",
        "model.pkl",
        "permutation_importance.csv",
        "permutation_importance.png",
        "predictions.csv",
        "run.log",
    ]
    importances = pd.read_csv(folder / "permutation_importance.csv")
    assert list(importances.columns) == ["repetition", "variable", "value", "fold"]
    assert len(importances) == 5 * 10 * 4  # folds, repetitions, features


def test_metrics_match_predictions(tmp_path, training_table):
    analysis(training_table, tmp_path, "--n_splits", 4)

    folder = run_dir(tmp_path / "run")
    metrics = json.loads((folder / "metrics.json").read_text())
    predictions = pd.read_csv(folder / "predictions.csv", dtype=str)
    correct = predictions["y_true"] == predictions["y_pred"]
    classes = [str(c) for c in CLASSES]
    assert metrics["classes"] == classes
    assert metrics["features"] == list(training_table.columns[1:])
    assert metrics["overall"]["accuracy"] == pytest.approx(correct.mean())
    assert len(metrics["folds"]) == 4
    accuracies = [fold["accuracy"] for fold in metrics["folds"]]
    assert metrics["fold_mean"]["accuracy"] == pytest.approx(np.mean(accuracies))
    assert metrics["fold_std"]["accuracy"] == pytest.approx(np.std(accuracies))
    expected = pd.crosstab(predictions["y_true"], predictions["y_pred"])
    expected = expected.reindex(index=classes, columns=classes, fill_value=0)
    assert metrics["confusion_matrix"] == expected.to_numpy().tolist()
    counts = training_table["target"].astype(str).value_counts()
    assert metrics["samples"] == counts.to_dict()
    assert {c: v["support"] for c, v in metrics["per_class"].items()} == (
        counts.to_dict()
    )


def test_class_missing_from_the_test_split(tmp_path, training_table, caplog):
    """The confusion matrix keeps a row for every class"""
    rare = training_table[training_table["target"] == CLASSES[2]].head(2)
    table = pd.concat([training_table[training_table["target"] != CLASSES[2]], rare])

    analysis(table, tmp_path, "--n_splits", 3)

    folder = run_dir(tmp_path / "run")
    metrics = json.loads((folder / "metrics.json").read_text())
    assert np.shape(metrics["confusion_matrix"]) == (3, 3)
    assert "fewer than the 3 folds" in (folder / "run.log").read_text()


def test_removed_classes_are_recorded(tmp_path, training_table):
    rare = training_table[training_table["target"] == CLASSES[2]].head(3)
    table = pd.concat([training_table[training_table["target"] != CLASSES[2]], rare])

    model = analysis(table, tmp_path, "--remove_classes_smaller_than", 5)

    metrics = run_dir(tmp_path / "run") / "metrics.json"
    assert json.loads(metrics.read_text())["removed_classes"] == [str(CLASSES[2])]
    assert list(model.classes_) == [str(c) for c in CLASSES[:2]]


def test_runs_do_not_share_a_log_or_folder(tmp_path, training_table):
    analysis(training_table, tmp_path)
    csv = tmp_path / "table.csv"
    for _ in range(2):
        run_cli(
            "analysis",
            "--input",
            csv,
            "--out_prefix",
            "again",
            "--out_folder",
            tmp_path / "again",
            "--n_estimators",
            5,
            *CSV_ARGS,
        )

    folders = [run_dir(tmp_path / "run"), *(tmp_path / "again").iterdir()]
    assert len(folders) == 3
    for folder in folders:
        log = (folder / "run.log").read_text()
        assert log.count("Overall results") == 1
        assert "\x1b" not in log


@pytest.mark.parametrize("command", ["analysis", "feature_selection"])
def test_wrong_separator_raises(tmp_path, training_table, command):
    csv = tmp_path / "table.csv"
    training_table.to_csv(csv, index=False, sep=";", decimal=",")

    with pytest.raises(ValueError, match="only one column"):
        run_cli(
            command,
            "--input",
            csv,
            "--out_prefix",
            "run",
            "--out_folder",
            tmp_path / "out",
            *CSV_ARGS,
        )


def test_semicolon_separated_table(tmp_path, training_table):
    csv = tmp_path / "table.csv"
    table = training_table.assign(band0=training_table["band0"] + 0.5)
    table.to_csv(csv, index=False, sep=";", decimal=",")

    run_cli(
        "analysis",
        "--input",
        csv,
        "--out_prefix",
        "run",
        "--out_folder",
        tmp_path / "out",
        "--n_estimators",
        5,
        "--separator",
        ";",
        "--decimal",
        ",",
        *CSV_ARGS,
    )

    assert (run_dir(tmp_path / "out") / "model.pkl").exists()


def test_wrong_decimal_raises(tmp_path, training_table):
    table = training_table.assign(band1="1,5")

    with pytest.raises(ValueError, match="not numbers: band1"):
        analysis(table, tmp_path)


def feature_selection(table, tmp_path, *extra):
    """Returns the log"""
    csv = tmp_path / "table.v2.csv"
    table.to_csv(csv, index=False)
    out_folder = tmp_path / "selection"
    run_cli(
        "feature_selection",
        "--input",
        csv,
        "--out_prefix",
        "run",
        "--out_folder",
        out_folder,
        "--random_seed",
        0,
        *CSV_ARGS,
        *extra,
    )
    (log,) = out_folder.glob("*.log")
    assert log.name.startswith("run__table.v2__")
    return log.read_text()


def test_permutation_importance_of_every_feature(tmp_path, training_table):
    noise = np.random.default_rng(0).random(len(training_table))
    table = training_table.assign(noise=noise)

    log = feature_selection(table, tmp_path)

    ranking = log.split("10 repetitions")[1].split("Saved")[0]
    features = [line.split()[0] for line in ranking.strip().splitlines()[1:]]
    assert sorted(features) == sorted(table.columns[1:])
    assert features[-1] == "noise"


def test_sequential_selector(tmp_path, training_table):
    log = feature_selection(
        training_table,
        tmp_path,
        "--sequential_feature_selector",
        "--n_features_to_select",
        3,
    )

    selected = log.split("Selected features:")[1].split("Saved")[0]
    assert len(selected.strip().splitlines()) == 3


def test_sequential_selector_default_feature_count(tmp_path, training_table):
    log = feature_selection(training_table, tmp_path, "--sequential_feature_selector")

    assert "Selected features:" in log


@pytest.mark.parametrize("command", [analysis, feature_selection])
def test_missing_label_raises(tmp_path, training_table, command):
    table = training_table.astype({"target": float})
    table.loc[table.index[0], "target"] = np.nan

    with pytest.raises(ValueError, match="target column"):
        command(table, tmp_path)


def cross_validation(table, repeats=3):
    from point_eo import training

    X = table.iloc[:, 1:].to_numpy()
    y = table["target"].astype(str).to_numpy()
    model = training.build_random_forest(n_estimators=10, random_state=0)
    return (
        X,
        y,
        model,
        training.cross_validate(
            model, X, y, n_splits=3, random_state=0, importance_repeats=repeats
        ),
    )


def test_importance_ranking_uses_held_out_folds(training_table):
    from point_eo.importance import importance_frame, importance_ranking

    noise = np.random.default_rng(0).random(len(training_table))
    table = training_table.assign(noise=noise)
    names = list(table.columns[1:])
    *_, cv = cross_validation(table)

    frame = importance_frame(cv.folds, names)
    ranking = importance_ranking(cv.folds, names)

    assert len(frame) == 3 * 3 * len(names)  # folds, repetitions, features
    assert sorted(ranking["feature"]) == sorted(names)
    assert ranking["feature"].iloc[-1] == "noise"
    assert ranking["importance"].is_monotonic_decreasing


def test_select_features(training_table):
    from point_eo.selection import select_features

    names = list(training_table.columns[1:])
    X, y, model, _ = cross_validation(training_table, repeats=0)

    selected = select_features(model, X, y, names, n_features=2)

    assert len(selected) == 2
    assert set(selected) <= set(names)
    assert not hasattr(model, "classes_")  # the estimator is not fitted


def test_smaller_tree_options_reach_the_model(tmp_path, training_table):
    model = analysis(
        training_table,
        tmp_path,
        "--min_samples_leaf",
        7,
        "--max_samples",
        0.5,
    )

    assert model.min_samples_leaf == 7
    assert model.max_samples == 0.5


def test_tree_options_shrink_the_forest(training_table):
    from point_eo import training

    X = training_table.iloc[:, 1:].to_numpy()
    y = training_table["target"].astype(str).to_numpy()

    full = training.build_random_forest(n_estimators=5, random_state=0).fit(X, y)
    small = training.build_random_forest(
        n_estimators=5, min_samples_leaf=10, max_samples=50, random_state=0
    ).fit(X, y)

    nodes = lambda forest: sum(t.tree_.node_count for t in forest.estimators_)  # noqa: E731
    assert nodes(small) < nodes(full)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("1000", 1000), ("1", 1), ("0.3", 0.3)],
)
def test_sample_size_accepts_counts_and_fractions(text, expected):
    from point_eo.cli.common import sample_size

    value = sample_size(text)
    assert value == expected
    assert type(value) is type(expected)


@pytest.mark.parametrize("text", ["0", "-5", "1.0", "1.5", "0.0", "abc"])
def test_sample_size_rejects_other_values(text):
    import argparse

    from point_eo.cli.common import sample_size

    with pytest.raises(argparse.ArgumentTypeError):
        sample_size(text)
