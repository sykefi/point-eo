"""The GeoPackage of sample_raster, how analysis reads it, and spatial blocks"""

import json
import logging

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pytest
import rasterio as rio
from conftest import (
    BANDS,
    BLOCK_ARGS,
    CLASSES,
    TRANSFORM,
    class_index,
    pixel_points,
    run_cli,
    save_samples,
    write_raster,
)

from point_eo import tables
from point_eo.model import load_model
from point_eo.sampling import sample_raster

BAND_COLUMNS = [f"band{i}" for i in range(BANDS)]
NAMES = ["B02", "B03", "B04", "B08"]


@pytest.fixture
def described_path(tmp_path, raster_data):
    path = write_raster(tmp_path / "described.tif", raster_data)
    with rio.open(path, "r+") as dst:
        dst.descriptions = NAMES
    return path


@pytest.fixture
def site_points(tmp_path, sample_pixels):
    """Points in another CRS with a target and two more attributes"""
    targets = [CLASSES[class_index()[p]] for p in sample_pixels]
    path = pixel_points(
        tmp_path / "points.gpkg", sample_pixels, targets, crs="EPSG:4326"
    )
    points = gpd.read_file(path)
    points["site"] = [f"site{i % 6}" for i in range(len(points))]
    points["height"] = np.arange(len(points)) / 10
    points.to_file(path)
    return path


def sample(points, raster, out_folder, *extra, target="target"):
    run_cli(
        "sample_raster",
        "--points",
        points,
        "--input_raster",
        raster,
        "--target",
        target,
        "--out_folder",
        out_folder,
        *extra,
    )
    (path,) = out_folder.glob("*.gpkg")
    return path


def analysis(table, tmp_path, *extra, name="run"):
    out_folder = tmp_path / name
    run_cli(
        "analysis",
        "--input",
        table,
        "--out_prefix",
        name,
        "--out_folder",
        out_folder,
        "--n_estimators",
        5,
        "--no_permutation_importance",
        *extra,
    )
    (folder,) = out_folder.iterdir()
    return folder


# sample_raster


def test_gpkg_keeps_attributes_in_the_raster_crs(
    tmp_path, site_points, raster_path, sample_pixels
):
    path = sample(site_points, raster_path, tmp_path / "out")

    frame = gpd.read_file(path)
    assert list(frame.columns) == [
        "target",
        "site",
        "height",
        *BAND_COLUMNS,
        "geometry",
    ]
    assert frame.crs.to_epsg() == 32635
    rows, cols = np.array(sample_pixels).T
    x, y = TRANSFORM * (cols + 0.5, rows + 0.5)
    np.testing.assert_allclose(frame.geometry.x, x, atol=0.01)
    np.testing.assert_allclose(frame.geometry.y, y, atol=0.01)
    metadata = pyogrio.read_info(path)["layer_metadata"]
    assert metadata[tables.TARGET_KEY] == "target"
    assert json.loads(metadata[tables.BANDS_KEY]) == BAND_COLUMNS
    assert json.loads(metadata[tables.DESCRIPTIONS_KEY]) == [None] * BANDS


def test_minimal_csv_and_shp(tmp_path, site_points, raster_path):
    path = sample(
        site_points, raster_path, tmp_path / "out", "--minimal", "--csv", "--shp"
    )

    frame = gpd.read_file(path)
    assert list(frame.columns) == ["target", *BAND_COLUMNS, "geometry"]
    csv = pd.read_csv(path.with_suffix(".csv"))
    assert list(csv.columns) == ["target", *BAND_COLUMNS, "x", "y"]
    np.testing.assert_allclose(csv["x"], frame.geometry.x)
    assert len(gpd.read_file(path.with_suffix(".shp"))) == len(frame)


def test_caller_points_are_not_changed(site_points, raster_path):
    points = gpd.read_file(site_points)
    before = points.copy()

    sampled = sample_raster(points, raster_path, target="target")

    pd.testing.assert_frame_equal(points, before)
    assert sampled.points.crs.to_epsg() == 32635


def test_bands_are_named_by_their_descriptions(tmp_path, site_points, described_path):
    path = sample(site_points, described_path, tmp_path / "out")

    assert list(gpd.read_file(path).columns)[3:-1] == NAMES
    table = tables.read_table(path)
    assert table.raster_descriptions == NAMES


@pytest.mark.parametrize("descriptions", [["a", "A", "b", "c"], ["a", "", "b", "c"]])
def test_unusable_descriptions_are_not_used(
    tmp_path, site_points, raster_data, descriptions
):
    raster = write_raster(tmp_path / "r.tif", raster_data)
    with rio.open(raster, "r+") as dst:
        dst.descriptions = descriptions

    sampled = sample_raster(site_points, raster, target="target")

    assert sampled.bands == BAND_COLUMNS


def test_fid_column_is_renamed(tmp_path, site_points, raster_path, caplog):
    points = gpd.read_file(site_points)
    points["FID"] = 1  # repeated values would make the GeoPackage fail
    path = tmp_path / "fid.geojson"
    points.to_file(path)

    out = sample(path, raster_path, tmp_path / "out")

    assert "FID_original" in gpd.read_file(out).columns
    assert "renaming the column FID" in caplog.text


@pytest.mark.parametrize(
    ("names", "message"),
    [
        (["height", "b", "c", "d"], "same name.*height"),
        (["Site", "b", "c", "d"], "same name"),
        (["b1", "B1", "c", "d"], "same name"),
        (["geom", "b", "c", "d"], "cannot be named geom"),
        (["a", "b", "fid", "d"], "cannot be named fid"),
    ],
)
def test_clashing_names_raise(site_points, raster_path, names, message):
    with pytest.raises(ValueError, match=message):
        sample_raster(site_points, raster_path, target="target", band_names=names)


def test_minimal_avoids_attribute_clashes(site_points, raster_path):
    names = ["height", "b", "c", "d"]

    sampled = sample_raster(
        site_points, raster_path, target="target", band_names=names, minimal=True
    )

    assert list(sampled.points.columns) == ["target", "geometry", *names]


def test_csv_needs_x_and_y_free(tmp_path, site_points, raster_path):
    points = gpd.read_file(site_points)
    points["x"] = 1.0
    path = tmp_path / "with_x.gpkg"
    points.to_file(path)

    with pytest.raises(ValueError, match="already have x"):
        sample(path, raster_path, tmp_path / "out", "--csv")
    assert not (tmp_path / "out").exists()
    sample(path, raster_path, tmp_path / "out2", "--csv", "--minimal")


# read_table


def test_metadata_gives_target_and_features(tmp_path, training_table):
    path = save_samples(tmp_path / "t.gpkg", training_table)

    table = tables.read_table(path)

    assert table.target.name == "target"
    assert table.feature_names == BAND_COLUMNS
    assert table.feature_bands == [1, 2, 3, 4]
    assert table.extra is None


def test_flags_override_the_metadata(tmp_path, training_table):
    table = training_table.assign(other=1.5)
    path = save_samples(tmp_path / "t.gpkg", table)

    read = tables.read_table(path, features=["band3", "other", "band[01]"])

    assert read.feature_names == ["band3", "other", "band0", "band1"]
    assert read.feature_bands == [4, None, 1, 2]

    other = tables.read_table(path, target="band0")
    assert other.feature_names == BAND_COLUMNS[1:]


def test_patterns_leave_out_target_and_extra(tmp_path, training_table):
    path = save_samples(tmp_path / "t.gpkg", training_table.assign(site=1))

    read = tables.read_table(path, features=["*"], extra=["site"])

    assert read.feature_names == BAND_COLUMNS


def test_pattern_without_a_match(tmp_path, training_table):
    path = save_samples(tmp_path / "t.gpkg", training_table)

    with pytest.raises(ValueError, match=r"No feature column Z\*, z"):
        tables.read_table(path, features=["Z*", "z"])


def test_coordinates_of_the_geometry(tmp_path, training_table):
    path = save_samples(tmp_path / "t.gpkg", training_table)

    read = tables.read_table(path, coordinates=True)

    assert list(read.extra.columns) == ["x", "y"]
    assert read.crs.to_epsg() == 32635
    assert read.extra["x"].between(500_000, 500_640).all()


@pytest.mark.parametrize("kind", ["gpkg", "csv"])
def test_table_without_metadata_needs_both(tmp_path, training_table, kind):
    if kind == "gpkg":
        path = tmp_path / "plain.gpkg"
        saved = save_samples(tmp_path / "t.gpkg", training_table)
        gpd.read_file(saved).to_file(path)  # as if saved again by another program
    else:
        path = tmp_path / "plain.csv"
        training_table.to_csv(path, index=False)

    for kwargs in ({}, {"target": "target"}, {"features": ["band0"]}):
        with pytest.raises(ValueError, match=r"--target, --features.*Columns: target"):
            tables.read_table(path, **kwargs)
    read = tables.read_table(path, target="target", features=["band*"])
    assert read.feature_names == BAND_COLUMNS
    assert read.feature_bands is None


def test_tables_without_geometry_do_not_count(tmp_path, training_table):
    path = save_samples(tmp_path / "t.gpkg", training_table)
    pyogrio.write_dataframe(pd.DataFrame({"a": [1]}), path, layer="layer_styles")

    assert tables.read_table(path).feature_names == BAND_COLUMNS


# analysis and feature_selection


def test_analysis_uses_the_metadata_and_blocks(tmp_path, training_table, caplog):
    path = save_samples(tmp_path / "t.gpkg", training_table)

    folder = analysis(path, tmp_path, *BLOCK_ARGS)

    bundle, _ = load_model(folder / "model.pkl")
    assert bundle.feature_names == BAND_COLUMNS
    assert bundle.feature_bands == [1, 2, 3, 4]
    predictions = pd.read_csv(folder / "predictions.csv")
    assert {"x", "y"} <= set(predictions.columns)
    # every block is in one fold only
    blocks = predictions[["x", "y"]] // 100
    assert predictions.groupby([blocks.x, blocks.y])["fold"].nunique().max() == 1
    log = (folder / "run.log").read_text()
    assert "spatial blocks of 100 metre" in log
    assert "blocks with points" in log


def test_default_block_size(tmp_path, training_table):
    """Points 1 km apart or more, so that there are many blocks of 10 km"""
    rng = np.random.default_rng(0)
    path = save_samples(tmp_path / "t.gpkg", training_table)
    frame = gpd.read_file(path)
    n = len(frame)
    frame.geometry = gpd.points_from_xy(
        rng.uniform(400_000, 600_000, n), rng.uniform(7_400_000, 7_600_000, n)
    )
    wide = tmp_path / "wide.gpkg"
    frame.to_file(wide, layer_metadata=pyogrio.read_info(path)["layer_metadata"])

    folder = analysis(wide, tmp_path)

    options = json.loads((folder / "metrics.json").read_text())["options"]
    assert options["cv"] == "spatial_blocks"
    assert options["block_size"] == 10_000


def test_default_blocks_that_are_too_few(tmp_path, training_table):
    path = save_samples(tmp_path / "t.gpkg", training_table)

    with pytest.raises(ValueError, match=r"1 groups for 5 folds.*smaller blocks"):
        analysis(path, tmp_path)


def test_geographic_coordinates_are_projected(tmp_path, training_table, caplog):
    path = save_samples(tmp_path / "t.gpkg", training_table, crs="EPSG:4326")

    folder = analysis(path, tmp_path, *BLOCK_ARGS)

    log = (folder / "run.log").read_text()
    assert "geographic" in log and "UTM zone 35N" in log
    assert "blocks of 100 metre" in log
    predictions = pd.read_csv(folder / "predictions.csv")
    assert predictions["x"].between(20, 35).all()  # as in the geometry


def test_class_in_few_blocks_warns(tmp_path, training_table, caplog):
    path = save_samples(tmp_path / "t.gpkg", training_table)
    frame = gpd.read_file(path)
    rare = frame.index[frame["target"] == CLASSES[0]]
    frame.loc[rare, "geometry"] = frame.geometry[rare[0]]
    moved = tmp_path / "moved.gpkg"
    frame.to_file(moved, layer_metadata=pyogrio.read_info(path)["layer_metadata"])

    with caplog.at_level(logging.WARNING):
        analysis(moved, tmp_path, *BLOCK_ARGS)

    assert f"Class {CLASSES[0]} is in 1 groups" in caplog.text


def test_group_without_a_value(tmp_path, training_table):
    table = training_table.assign(site=[None, *["a", "b"] * 100][: len(training_table)])
    path = save_samples(tmp_path / "t.gpkg", table)

    with pytest.raises(ValueError, match=r"without a value.*site"):
        analysis(path, tmp_path, "--cv", "group", "--group_column", "site")


def test_x_column_is_for_csv(tmp_path, training_table):
    path = save_samples(tmp_path / "t.gpkg", training_table)

    with pytest.raises(ValueError, match="for CSV input"):
        analysis(path, tmp_path, "--x_column", "east")


def test_features_file(tmp_path, training_table):
    path = save_samples(tmp_path / "t.gpkg", training_table)
    names = tmp_path / "features.txt"
    names.write_text("﻿band2\n\nband[01]\n", encoding="utf-8")

    folder = analysis(path, tmp_path, *BLOCK_ARGS, "--features_file", names)

    bundle, _ = load_model(folder / "model.pkl")
    assert bundle.feature_names == ["band2", "band0", "band1"]
    assert bundle.feature_bands == [3, 1, 2]


def test_features_and_features_file_exclude_each_other(tmp_path, capsys):
    with pytest.raises(SystemExit):
        analysis(
            tmp_path / "t.gpkg", tmp_path, "--features", "a", "--features_file", "b"
        )
    assert "not allowed with" in capsys.readouterr().err


def test_feature_that_is_not_a_band_warns(tmp_path, training_table, caplog):
    path = save_samples(tmp_path / "t.gpkg", training_table.assign(height=1.0))

    folder = analysis(path, tmp_path, *BLOCK_ARGS, "--features", "band0,height")

    assert "height are not bands" in caplog.text
    bundle, _ = load_model(folder / "model.pkl")
    assert bundle.feature_bands == [1, None]


def test_feature_selection_on_a_gpkg(tmp_path, training_table):
    path = save_samples(tmp_path / "t.gpkg", training_table)

    run_cli(
        "feature_selection",
        "--input",
        path,
        "--out_prefix",
        "fs",
        "--out_folder",
        tmp_path / "fs",
        *BLOCK_ARGS,
    )

    (log,) = (tmp_path / "fs").glob("*.log")
    assert "spatial blocks" in log.read_text()


def test_sequential_selector_splits_by_block(tmp_path, training_table, monkeypatch):
    from sklearn import feature_selection as sklearn_selection

    from point_eo import selection

    used = {}

    class Recording(sklearn_selection.SequentialFeatureSelector):
        def fit(self, X, y=None, **params):
            used["cv"] = self.cv
            return super().fit(X, y, **params)

    monkeypatch.setattr(selection, "SequentialFeatureSelector", Recording)
    path = save_samples(tmp_path / "t.gpkg", training_table)

    run_cli(
        "feature_selection",
        "--input",
        path,
        "--out_prefix",
        "fs",
        "--out_folder",
        tmp_path / "fs",
        "--sequential_feature_selector",
        "--n_features_to_select",
        1,
        *BLOCK_ARGS,
    )

    table = tables.read_table(path, coordinates=True)
    blocks = [tuple(xy) for xy in (table.extra // 100).to_numpy()]
    assert len(used["cv"]) == 5
    for train, test in used["cv"]:
        assert not {blocks[i] for i in train} & {blocks[i] for i in test}
