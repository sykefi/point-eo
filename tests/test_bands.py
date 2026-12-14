"""Which bands of a raster a model reads"""

import logging

import numpy as np
import pytest
import rasterio as rio
from conftest import BANDS, BLOCK_ARGS, pixel_points, run_cli, write_raster
from sklearn.ensemble import RandomForestClassifier

from point_eo.inference import predict_array, predict_points, predict_raster
from point_eo.model import ModelBundle, load_model
from point_eo.sampling import sample_raster

NAMES = ["B02", "B03", "B04", "B08"]


def two_band_model(training_table, columns, **kwargs):
    model = RandomForestClassifier(n_estimators=5, random_state=0).fit(
        training_table[columns].to_numpy(), training_table["target"].to_numpy()
    )
    return ModelBundle.from_estimator(model, **kwargs)


def read_classes(result):
    with rio.open(result.outputs["class"]) as src:
        return src.read(1)


def expected_classes(bundle, data):
    """The class codes of a (features, y, x) array, 255 where a band is 0"""
    valid = (data != 0).all(axis=0)
    proba = predict_array(bundle, data, valid)
    codes = np.full(valid.shape, 255)
    codes[valid] = proba[:, valid].argmax(axis=0) + 1
    return codes


def described(tmp_path, data, descriptions, name="r.tif"):
    path = write_raster(tmp_path / name, data)
    with rio.open(path, "r+") as dst:
        dst.descriptions = descriptions
    return path


def test_feature_bands_are_read(tmp_path, training_table, raster_path, raster_data):
    bundle = two_band_model(
        training_table,
        ["band3", "band1"],
        feature_names=["band3", "band1"],
        feature_bands=[4, 2],
    )

    result = predict_raster(
        bundle, raster_path, tmp_path / "out", outputs=["class"], tile_size=16
    )

    np.testing.assert_array_equal(
        read_classes(result), expected_classes(bundle, raster_data[[3, 1]])
    )


def test_nodata_is_judged_on_the_bands_used(
    tmp_path, training_table, raster_path, raster_data
):
    # pixel (30, 40) is nodata in band 1 of the raster only
    assert raster_data[0, 30, 40] == 0
    bundle = two_band_model(
        training_table,
        ["band1", "band2"],
        feature_names=["band1", "band2"],
        feature_bands=[2, 3],
    )

    result = predict_raster(bundle, raster_path, tmp_path / "out", outputs=["class"])

    assert read_classes(result)[30, 40] != 255


def test_bands_are_found_by_description(tmp_path, training_table, raster_data):
    bundle = two_band_model(
        training_table, ["band1", "band2"], feature_names=["B03", "B04"]
    )
    # another order, and one band more
    raster = described(
        tmp_path,
        np.concatenate([raster_data[[2, 1, 0, 3]], raster_data[:1]]),
        ["B04", "B03", "B02", "B08", "extra"],
    )

    result = predict_raster(bundle, raster, tmp_path / "out", outputs=["class"])

    np.testing.assert_array_equal(
        read_classes(result), expected_classes(bundle, raster_data[[1, 2]])
    )


def test_default_names_of_a_subset_are_band_numbers(training_table):
    bundle = two_band_model(
        training_table, ["band2", "band0"], feature_names=["band2", "band0"]
    )

    assert bundle.check_bands(BANDS, [None] * BANDS) == [3, 1]
    with pytest.raises(ValueError, match=r"band 3 .* only 2 bands"):
        bundle.check_bands(2)


def test_band_numbers_beat_descriptions_and_warn(training_table, caplog):
    bundle = two_band_model(
        training_table,
        ["band0", "band1"],
        feature_names=["B02", "B03"],
        feature_bands=[1, 2],
    )

    with caplog.at_level(logging.WARNING):
        assert bundle.check_bands(4, ["B03", "B02", "B04", "B08"]) == [1, 2]

    assert "at other positions (2, 1)" in caplog.text


def test_feature_that_is_not_a_band_is_refused(tmp_path, training_table, raster_path):
    bundle = two_band_model(
        training_table,
        ["band0", "band1"],
        feature_names=["band0", "height"],
        feature_bands=[1, None],
    )

    with pytest.raises(ValueError, match="height are not bands"):
        predict_raster(bundle, raster_path, tmp_path / "out")


@pytest.mark.parametrize("feature_bands", [[1], [1, 1], [0, 1]])
def test_feature_bands_are_checked(training_table, feature_bands):
    with pytest.raises(ValueError, match="feature_bands"):
        two_band_model(
            training_table,
            ["band0", "band1"],
            feature_names=["a", "b"],
            feature_bands=feature_bands,
        )


def test_old_bundle_without_feature_bands(training_table):
    bundle = two_band_model(training_table, ["band0"])
    del bundle.__dict__["feature_bands"]  # as unpickled from format 1

    assert bundle.feature_bands is None
    assert bundle.check_bands(1) == [1]


def test_points_with_described_bands_and_default_names(
    tmp_path, training_table, raster_data
):
    bundle = two_band_model(
        training_table, ["band2", "band0"], feature_names=["band2", "band0"]
    )
    raster = described(tmp_path, raster_data, NAMES)
    points = pixel_points(tmp_path / "p.gpkg", [(30, 5), (40, 50)], [1, 2])

    result = predict_points(bundle, sample_raster(points, raster, target="target"))

    expected = bundle.estimator.predict_proba(
        np.stack([raster_data[[2, 0], 30, 5], raster_data[[2, 0], 40, 50]])
    )
    np.testing.assert_allclose(result["confidence"], expected.max(axis=1))


def test_train_on_selected_bands_and_predict(tmp_path, raster_data, sample_pixels):
    """The commands: a subset of the bands in another order, then predict"""
    raster = described(tmp_path, raster_data, NAMES)
    points = pixel_points(
        tmp_path / "p.gpkg", sample_pixels, [p[1] // 22 for p in sample_pixels]
    )
    run_cli(
        "sample_raster",
        "--points",
        points,
        "--input_raster",
        raster,
        "--target",
        "target",
        "--out_folder",
        tmp_path / "samples",
    )
    (table,) = (tmp_path / "samples").glob("*.gpkg")
    run_cli(
        "analysis",
        "--input",
        table,
        "--out_prefix",
        "rf",
        "--out_folder",
        tmp_path / "models",
        "--n_estimators",
        5,
        "--features",
        "B08,B03",
        *BLOCK_ARGS,
    )
    (run,) = (tmp_path / "models").iterdir()
    run_cli(
        "predict",
        "--model",
        run / "model.pkl",
        "--input_raster",
        raster,
        "--out_folder",
        tmp_path / "maps",
        "--verbose",
        0,
    )

    bundle, _ = load_model(run / "model.pkl")
    assert bundle.feature_bands == [4, 2]
    with rio.open(next((tmp_path / "maps").glob("*_S.tif"))) as src:
        np.testing.assert_array_equal(
            src.read(1), expected_classes(bundle, raster_data[[3, 1]])
        )
