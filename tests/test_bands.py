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
    # as unpickled from format 1
    del bundle.__dict__["feature_bands"], bundle.__dict__["raster_descriptions"]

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


# A model that knows the band descriptions of its training raster

S2 = ["B02", "B03", "B04", "B08", "B11"]
TRAINED = ["B04", "B08"]  # bands 3 and 4 of S2


def trained_model(training_table, descriptions=S2, names=TRAINED):
    return two_band_model(
        training_table,
        ["band0", "band1"],
        feature_names=names,
        feature_bands=[3, 4],
        raster_descriptions=descriptions,
    )


@pytest.mark.parametrize(
    ("trained", "raster", "bands", "warning"),
    [
        pytest.param(S2, S2, [3, 4], None, id="training raster"),
        pytest.param(S2, S2[::-1], [3, 2], None, id="reordered"),
        pytest.param(S2, ["B04", "B08"], [1, 2], None, id="only the model's bands"),
        pytest.param(S2, ["x", *S2], [4, 5], None, id="band in front"),
        pytest.param(S2, [None] * 5, [3, 4], "does not name", id="no descriptions"),
        pytest.param([None] * 5, [None] * 5, [3, 4], None, id="never named"),
        pytest.param(
            [None] * 5, S2, [3, 4], "did not name", id="training was not named"
        ),
        pytest.param(
            [f"{b}_2018" for b in S2],
            [f"{b}_2019" for b in S2],
            [3, 4],
            "names differ",
            id="other year",
        ),
        pytest.param(
            S2,
            ["B02", "B03", "B04", "B8A", "B11"],
            [3, 4],
            "names differ",
            id="one band renamed",
        ),
        pytest.param(
            ["B04", "B08", "B04", "B08"],
            ["B04", "B08", "B04", "B08"],
            [3, 4],
            None,
            id="repeated names",
        ),
    ],
)
def test_bands_follow_the_training_raster(
    training_table, caplog, trained, raster, bands, warning
):
    bundle = trained_model(training_table, trained)

    with caplog.at_level(logging.WARNING):
        assert bundle.check_bands(len(raster), raster) == bands

    if warning:
        assert warning in caplog.text
    else:
        assert not caplog.text


@pytest.mark.parametrize(
    ("trained", "raster"),
    [
        pytest.param(S2, ["B08", "B02", "B03", "x", "B11"], id="one gone, one moved"),
        pytest.param(S2, ["B02", "B03", "B08", "B8A"], id="one gone, others shifted"),
        pytest.param(
            ["B04", "B08", "B04", "B08"],
            ["x", "B04", "B08", "B04", "B08"],
            id="repeated names, shifted",
        ),
    ],
)
def test_bands_that_cannot_all_be_placed_raise(training_table, trained, raster):
    bundle = trained_model(training_table, trained)

    with pytest.raises(ValueError, match=r"(?s)training band .*--bands"):
        bundle.check_bands(len(raster), raster)
    # chosen by hand
    assert bundle.check_bands(len(raster), raster, bands=[2, 1]) == [2, 1]


def test_names_given_by_band_names_do_not_matter(training_table, caplog):
    for names in (["red", "nir"], ["B08", "B04"]):  # also swapped real names
        bundle = trained_model(training_table, names=names)

        assert bundle.check_bands(5, S2) == [3, 4]
        assert bundle.check_bands(5, S2[::-1]) == [3, 2]


@pytest.mark.parametrize(
    ("bands", "message"),
    [
        ([1], "one band for each of the 2 features"),
        ([1, 9], "has bands 1 to 5"),
        ([2, 2], "twice"),
    ],
)
def test_bands_given_by_hand_are_checked(training_table, bands, message):
    with pytest.raises(ValueError, match=message):
        trained_model(training_table).check_bands(5, S2, bands=bands)


def test_bands_given_by_hand_for_a_bare_model(model, tmp_path, raster_data):
    order = [3, 2, 1, 0]
    raster = write_raster(tmp_path / "r.tif", raster_data[order])

    by_hand = predict_raster(
        model, raster, tmp_path / "a", outputs=["class"], bands=[4, 3, 2, 1]
    )
    original = write_raster(tmp_path / "o.tif", raster_data)
    expected = predict_raster(model, original, tmp_path / "b", outputs=["class"])

    np.testing.assert_array_equal(read_classes(by_hand), read_classes(expected))


def test_descriptions_need_feature_bands(training_table):
    with pytest.raises(ValueError, match="raster_descriptions"):
        two_band_model(
            training_table,
            ["band0", "band1"],
            feature_names=TRAINED,
            raster_descriptions=S2,
        )


def test_other_bands_do_not_resume_tiles(training_table, tmp_path, raster_path):
    bundle = two_band_model(
        training_table, ["band0", "band1"], feature_names=["band0", "band1"]
    )
    kwargs = dict(outputs=["class"], keep_tiles=True, bands=[1, 2])
    predict_raster(bundle, raster_path, tmp_path / "out", **kwargs)

    with pytest.raises(FileExistsError, match="different bands"):
        predict_raster(
            bundle, raster_path, tmp_path / "out", **kwargs | {"bands": [2, 1]}
        )


def test_commands_with_band_names_on_a_rearranged_raster(
    tmp_path, raster_data, sample_pixels
):
    """Trained with --band_names, predicted on the training raster, on one with the
    bands in another order, and with --bands on one without names"""
    raster = described(tmp_path, raster_data, NAMES)
    points = pixel_points(
        tmp_path / "p.gpkg", sample_pixels, [p[1] // 22 for p in sample_pixels]
    )
    band_names = tmp_path / "names.txt"
    band_names.write_text("blue\ngreen\nred\nnir\n")
    run_cli(
        "sample_raster",
        "--points",
        points,
        "--input_raster",
        raster,
        "--target",
        "target",
        "--band_names",
        band_names,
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
        "nir,green",
        *BLOCK_ARGS,
    )
    (run,) = (tmp_path / "models").iterdir()
    bundle, _ = load_model(run / "model.pkl")
    assert bundle.feature_bands == [4, 2]
    assert bundle.raster_descriptions == NAMES

    def predict(name, path, *extra):
        out = tmp_path / name
        run_cli(
            "predict",
            "--model",
            run / "model.pkl",
            "--input_raster",
            path,
            "--out_folder",
            out,
            "--verbose",
            0,
            *extra,
        )
        with rio.open(next(out.glob("*_S.tif"))) as src:
            return src.read(1)

    expected = expected_classes(bundle, raster_data[[3, 1]])
    np.testing.assert_array_equal(predict("same", raster), expected)

    order = [3, 2, 1, 0]
    reordered = described(
        tmp_path, raster_data[order], [NAMES[i] for i in order], "reordered.tif"
    )
    np.testing.assert_array_equal(predict("reordered", reordered), expected)

    unnamed = write_raster(tmp_path / "unnamed.tif", raster_data[order])
    np.testing.assert_array_equal(
        predict("by_hand", unnamed, "--bands", "1,3"), expected
    )


@pytest.mark.parametrize("value", ["0,1", "a,b", ""])
def test_bad_band_list(value, capsys):
    with pytest.raises(SystemExit):
        run_cli(
            "predict",
            "--model",
            "m.pkl",
            "--input_raster",
            "r.tif",
            "--out_folder",
            "out",
            "--bands",
            value,
        )
    assert "band numbers from 1" in capsys.readouterr().err


def confidence_at(tmp_path, bundle, raster, pixels, **kwargs):
    """The confidence that predict_raster gives the pixels, 0 to 1"""
    result = predict_raster(
        bundle, raster, tmp_path / "map", outputs=["confidence"], **kwargs
    )
    rows, cols = np.array(pixels).T
    with rio.open(result.outputs["confidence"]) as src:
        return src.read(1)[rows, cols] * src.scales[0]


@pytest.mark.parametrize(
    ("order", "descriptions"),
    [
        pytest.param([0, 1, 2, 3], NAMES, id="training raster"),
        pytest.param([3, 2, 1, 0], NAMES[::-1], id="reordered"),
        pytest.param([3, 2, 1, 0], [None] * 4, id="no descriptions"),
        pytest.param([3, 2, 1, 0], ["a", "b", "c", "d"], id="other names"),
        pytest.param([0, 1, 2, 3], [*NAMES[:3], "x"], id="one band renamed"),
    ],
)
def test_points_are_read_as_predict_reads_them(
    tmp_path, training_table, raster_data, sample_pixels, order, descriptions
):
    """The column names, from --band_names, are those of the features, but the
    model knows its training bands: the columns do not decide"""
    bundle = two_band_model(
        training_table,
        ["band2", "band3"],
        feature_names=["red", "nir"],
        feature_bands=[3, 4],
        raster_descriptions=NAMES,
    )
    raster = write_raster(tmp_path / "r.tif", raster_data[order])
    if any(descriptions):
        with rio.open(raster, "r+") as dst:
            dst.descriptions = descriptions
    points = pixel_points(tmp_path / "p.gpkg", sample_pixels, [1] * len(sample_pixels))
    sampled = sample_raster(
        points,
        raster,
        target="target",
        band_names=["nir", "red", "g", "b"],
        duplicates="keep",
    )

    result = predict_points(bundle, sampled)

    np.testing.assert_allclose(
        result["confidence"],
        confidence_at(tmp_path, bundle, raster, sample_pixels),
        atol=0.5 / 254 + 1e-6,
    )


def test_points_raise_and_take_bands_like_predict(
    tmp_path, training_table, raster_data, sample_pixels
):
    bundle = two_band_model(
        training_table,
        ["band2", "band3"],
        feature_names=["red", "nir"],
        feature_bands=[3, 4],
        raster_descriptions=NAMES,
    )
    # one needed band is gone and the other has moved
    raster = described(tmp_path, raster_data, ["B08", "B03", "x", "y"])
    points = pixel_points(tmp_path / "p.gpkg", sample_pixels, [1] * len(sample_pixels))
    sampled = sample_raster(points, raster, target="target")

    for predict in (
        lambda: predict_points(bundle, sampled),
        lambda: predict_raster(bundle, raster, tmp_path / "out"),
    ):
        with pytest.raises(ValueError, match=r"(?s)training band .*--bands"):
            predict()

    result = predict_points(bundle, sampled, bands=[3, 1])
    np.testing.assert_allclose(
        result["confidence"],
        confidence_at(tmp_path, bundle, raster, sample_pixels, bands=[3, 1]),
        atol=0.5 / 254 + 1e-6,
    )


def test_points_refuse_a_feature_that_is_not_a_band(
    tmp_path, training_table, raster_path
):
    bundle = two_band_model(
        training_table,
        ["band0", "band1"],
        feature_names=["band0", "height"],
        feature_bands=[1, None],
    )
    points = pixel_points(tmp_path / "p.gpkg", [(30, 5)], [1])

    with pytest.raises(ValueError, match="height are not bands"):
        predict_points(bundle, sample_raster(points, raster_path, target="target"))
