"""--target, --features and the ways of splitting the data in cross-validation"""

import json

import numpy as np
import pytest
from conftest import BANDS, run_cli

from point_eo import tables, training
from point_eo.model import load_model

BAND_COLUMNS = [f"band{i}" for i in range(BANDS)]


@pytest.fixture
def located_table(training_table):
    """The training table with x, y and a group: 10 groups of 20 rows, each
    in its own 100 m square"""
    group = np.arange(len(training_table)) // 20
    rng = np.random.default_rng(2)
    return training_table.assign(
        x=500_000 + 1000 * (group % 5) + rng.uniform(0, 100, len(group)),
        y=7_500_000 + 1000 * (group // 5) + rng.uniform(0, 100, len(group)),
        group=group,
    )


def csv_of(table, tmp_path):
    path = tmp_path / "table.csv"
    table.to_csv(path, index=False)
    return path


def read_csv_table(path, **kwargs):
    kwargs = {"target": "target", "features": ["*"]} | kwargs
    return tables.read_table(path, **kwargs)


def analysis(table, tmp_path, *extra):
    out_folder = tmp_path / "run"
    run_cli(
        "analysis",
        "--input",
        csv_of(table, tmp_path),
        "--out_prefix",
        "run",
        "--out_folder",
        out_folder,
        "--n_estimators",
        10,
        "--n_splits",
        3,
        "--target",
        "target",
        *extra,
    )
    (folder,) = out_folder.iterdir()
    return folder


# read_table


def test_read_table_all_other_columns_by_pattern(tmp_path, training_table):
    table = read_csv_table(csv_of(training_table, tmp_path))

    assert table.target.name == "target"
    assert table.feature_names == BAND_COLUMNS
    assert table.extra is None
    assert table.feature_bands is None


def test_read_table_target_and_extra(tmp_path, located_table):
    reordered = located_table[[*BAND_COLUMNS, "x", "y", "group", "target"]]

    table = read_csv_table(csv_of(reordered, tmp_path), extra=["x", "y"])

    assert table.feature_names == [*BAND_COLUMNS, "group"]
    assert list(table.extra.columns) == ["x", "y"]


def test_read_table_features_are_ordered_as_given(tmp_path, located_table):
    table = read_csv_table(
        csv_of(located_table, tmp_path), features=["band2", "band0"], extra=["x"]
    )

    assert table.feature_names == ["band2", "band0"]


def test_features_in_extra_are_not_features(tmp_path, located_table):
    table = read_csv_table(
        csv_of(located_table, tmp_path), features=["band0", "x"], extra=["x"]
    )

    assert table.feature_names == ["band0"]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(target="nope"), "No target column nope"),
        (dict(features=["nope"]), "No feature column nope"),
        (dict(extra=["nope"]), "No extra column nope"),
        (dict(target="band0", features=["band0"]), "listed as a feature"),
        (dict(extra=["target"]), "cannot also be used"),
    ],
)
def test_read_table_errors(tmp_path, located_table, kwargs, message):
    with pytest.raises(ValueError, match=message):
        read_csv_table(csv_of(located_table, tmp_path), **kwargs)


def test_drop_small_classes_keeps_extra_rows(tmp_path, located_table):
    table = read_csv_table(csv_of(located_table, tmp_path), extra=["x", "y"])
    counts = table.target.value_counts()

    kept, removed = tables.drop_small_classes(table, counts.max())

    assert removed
    assert len(kept.extra) == len(kept.target) < len(table.target)
    assert kept.extra.index.equals(kept.target.index)


# spatial_blocks and cross_validate


def test_spatial_blocks():
    x = np.array([5.0, 9.0, 11.0, 5.0, -1.0])
    y = np.array([5.0, 9.0, 5.0, 15.0, 5.0])

    groups = training.spatial_blocks(x, y, 10)

    assert groups[0] == groups[1]
    assert len({groups[0], groups[2], groups[3], groups[4]}) == 4


def test_spatial_blocks_need_a_positive_size():
    with pytest.raises(ValueError, match="positive"):
        training.spatial_blocks(np.zeros(2), np.zeros(2), 0)


@pytest.mark.parametrize("n_splits", [1, 3])
def test_groups_are_not_split_over_folds(located_table, n_splits):
    X = located_table[BAND_COLUMNS].to_numpy()
    y = located_table["target"].astype(str).to_numpy()
    groups = located_table["group"].to_numpy()
    model = training.build_random_forest(n_estimators=5, random_state=0)

    cv = training.cross_validate(
        model, X, y, n_splits=n_splits, random_state=0, groups=groups
    )

    seen = set()
    for fold in cv.folds:
        fold_groups = set(groups[fold.test_index])
        assert not fold_groups & seen
        seen |= fold_groups
        outside = np.setdiff1d(np.arange(len(y)), fold.test_index)
        assert not fold_groups & set(groups[outside])


def test_too_few_groups_raise(located_table):
    X = located_table[BAND_COLUMNS].to_numpy()
    y = located_table["target"].astype(str).to_numpy()
    model = training.build_random_forest(n_estimators=5)

    with pytest.raises(ValueError, match="2 groups for 3 folds"):
        training.cross_validate(model, X, y, n_splits=3, groups=np.arange(len(y)) % 2)


# the commands


def test_analysis_target_and_features(tmp_path, located_table):
    reordered = located_table[["band3", "band1", "band0", "target"]]

    folder = analysis(
        reordered, tmp_path, "--features", "band0,band1", "--cv", "random"
    )

    bundle, _ = load_model(folder / "model.pkl")
    assert bundle.feature_names == ["band0", "band1"]
    assert bundle.estimator.n_features_in_ == 2


def test_analysis_spatial_blocks_excludes_coordinates(tmp_path, located_table):
    folder = analysis(
        located_table.drop(columns="group"),
        tmp_path,
        "--features",
        "*",
        "--block_size",
        500,
    )

    bundle, _ = load_model(folder / "model.pkl")
    assert bundle.feature_names == BAND_COLUMNS
    metrics = json.loads((folder / "metrics.json").read_text())
    assert metrics["features"] == BAND_COLUMNS
    assert metrics["options"]["cv"] == "spatial_blocks"


def test_analysis_group_column(tmp_path, located_table):
    folder = analysis(
        located_table[["target", *BAND_COLUMNS, "group"]],
        tmp_path,
        "--features",
        "*",
        "--cv",
        "group",
        "--group_column",
        "group",
    )

    bundle, _ = load_model(folder / "model.pkl")
    assert bundle.feature_names == BAND_COLUMNS


def test_group_cv_scores_below_random_on_clustered_labels(tmp_path):
    """Rows of a cluster share a random offset that is useless in a new
    cluster: random folds see it in training, group folds do not"""
    rng = np.random.default_rng(0)
    cluster = np.repeat(np.arange(30), 10)
    offset = rng.normal(0, 5, (30, 3))[cluster]
    label = rng.integers(0, 2, 30)[cluster]
    X = offset + rng.normal(0, 0.1, offset.shape)
    model = training.build_random_forest(n_estimators=20, random_state=0)
    y = label.astype(str)

    def accuracy(groups):
        cv = training.cross_validate(
            model, X, y, n_splits=3, random_state=0, groups=groups
        )
        return (cv.y_true == cv.y_pred).mean()

    assert accuracy(None) > 0.9 > accuracy(cluster)


@pytest.mark.parametrize(
    "args, message",
    [
        ([], "needs --block_size"),
        (["--cv", "group"], "needs --group_column"),
        (
            ["--block_size", 100, "--x_column", "east"],
            "No extra column east",
        ),
        (["--cv", "group", "--group_column", "nope"], "No extra column nope"),
        (["--cv", "random", "--target", "nope"], "No target column nope"),
    ],
)
def test_analysis_option_errors(tmp_path, located_table, args, message):
    with pytest.raises(ValueError, match=message):
        analysis(located_table, tmp_path, "--features", "band*", *args)


def test_feature_selection_accepts_cv(tmp_path, located_table):
    run_cli(
        "feature_selection",
        "--input",
        csv_of(located_table, tmp_path),
        "--out_prefix",
        "fs",
        "--out_folder",
        tmp_path / "fs",
        "--cv",
        "group",
        "--group_column",
        "group",
        "--target",
        "target",
        "--features",
        ",".join(BAND_COLUMNS),
    )

    assert list((tmp_path / "fs").glob("*.log"))


def test_coordinates_as_features_warn(tmp_path, located_table, caplog):
    analysis(
        located_table.drop(columns="group"),
        tmp_path,
        "--features",
        "*",
        "--cv",
        "random",
    )

    assert "x and y are used as features" in caplog.text
