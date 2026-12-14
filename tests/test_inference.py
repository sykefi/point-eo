"""The library functions behind `predict`"""

from functools import partial

import geopandas as gpd
import numpy as np
import pytest
import rasterio as rio
import shapely
from conftest import BANDS, CLASSES, CRS, HEIGHT, TRANSFORM, WIDTH, write_raster
from sklearn.base import clone

from point_eo import inference
from point_eo.inference import predict_array, predict_raster, valid_mask
from point_eo.postprocess import quantize


def expected_proba(model, data):
    pixels = data.reshape(BANDS, -1).T
    return model.predict_proba(pixels).T.reshape(len(CLASSES), HEIGHT, WIDTH)


def test_predict_array(model, raster_data, valid):
    proba = predict_array(model, raster_data, valid)

    assert proba.dtype == np.float32
    assert np.isnan(proba[:, ~valid]).all()
    np.testing.assert_allclose(
        proba[:, valid], expected_proba(model, raster_data)[:, valid], rtol=1e-6
    )


def test_predict_array_without_mask_classifies_everything(model, raster_data):
    assert not np.isnan(predict_array(model, raster_data)).any()


def test_predict_array_without_valid_pixels(model, raster_data):
    proba = predict_array(model, raster_data, np.zeros((HEIGHT, WIDTH), dtype=bool))

    assert np.isnan(proba).all()


def test_predict_array_checks_shapes(model, raster_data, valid):
    with pytest.raises(ValueError, match="bands"):
        predict_array(model, raster_data[:3])
    with pytest.raises(ValueError, match="mask"):
        predict_array(model, raster_data, valid[:-1])
    with pytest.raises(ValueError, match="bands, y, x"):
        predict_array(model, raster_data[0])


@pytest.mark.parametrize("nodata", [0, np.nan])
def test_pixel_is_nodata_when_any_band_is(nodata):
    data = np.array([[[nodata, nodata, 1.0]], [[nodata, 1.0, 1.0]]])

    np.testing.assert_array_equal(valid_mask(data, nodata), [[False, False, True]])


@pytest.mark.parametrize("nodata", [0, np.nan])
def test_pixel_is_nodata_when_all_bands_are(nodata):
    data = np.array([[[nodata, nodata, 1.0]], [[nodata, 1.0, 1.0]]])

    np.testing.assert_array_equal(
        valid_mask(data, nodata, "all"), [[False, True, True]]
    )


def test_unknown_policy_raises():
    with pytest.raises(ValueError, match="dropna must be one of any, all"):
        valid_mask(np.zeros((2, 1, 1)), 0, "some")


def read_proba(path):
    """Probabilities as 0..1 and the mask of predicted pixels"""
    with rio.open(path) as src:
        data = src.read()
        valid = ~(data == src.nodata).all(axis=0)
        return data * np.array(src.scales)[:, None, None], valid


def test_quantize():
    proba = np.array([0, 0.5, 0.999, 1, np.nan])

    np.testing.assert_array_equal(quantize(proba), [0, 127, 254, 254, 255])
    assert quantize(proba, 16).tolist() == [0, 32767, 65468, 65534, 65535]
    with pytest.raises(ValueError, match="bit_depth"):
        quantize(proba, 32)


@pytest.mark.parametrize("tile_size", [16, 23, 1000])
def test_predict_raster(tmp_path, model, raster_path, raster_data, valid, tile_size):
    result = predict_raster(model, raster_path, tmp_path, tile_size=tile_size)
    out = result.outputs["proba"]

    with rio.open(out) as src:
        assert src.transform == TRANSFORM
        assert src.crs == rio.CRS.from_string(CRS)
        assert src.nodata == 255
        assert list(src.descriptions) == [str(c) for c in CLASSES]
    proba, predicted = read_proba(out)
    np.testing.assert_array_equal(predicted, valid)
    np.testing.assert_allclose(
        proba[:, valid], expected_proba(model, raster_data)[:, valid], atol=0.5 / 254
    )
    assert result.tiles_dir is None
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "synth_C.tif",
        "synth_M.tif",
        "synth_S.qml",
        "synth_S.tif",
        "synth_classes.csv",
    ]
    for path in result.outputs.values():
        with rio.open(path) as src:
            assert src.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
            assert src.transform == TRANSFORM


def test_nodata_override(tmp_path, model, raster_data, valid):
    raster = write_raster(tmp_path / "undeclared.tif", raster_data, nodata=None)

    everything = predict_raster(model, raster, tmp_path / "a").outputs["proba"]
    overridden = predict_raster(model, raster, tmp_path / "b", nodata=0)
    overridden = overridden.outputs["proba"]

    assert read_proba(everything)[1].all()
    np.testing.assert_array_equal(read_proba(overridden)[1], valid)


def test_raster_without_data_leaves_nothing(tmp_path, model, raster_data):
    raster = write_raster(tmp_path / "empty.tif", raster_data * 0)

    with pytest.raises(RuntimeError, match="No valid pixels"):
        predict_raster(model, raster, tmp_path / "out")

    assert not list((tmp_path / "out").iterdir())


def pixel_box(rows, cols):
    (x0, y0), (x1, y1) = TRANSFORM * (cols[0], rows[0]), TRANSFORM * (cols[1], rows[1])
    return shapely.box(x0, y1, x1, y0)


def test_extent(tmp_path, model, raster_path, raster_data):
    # A triangle: the lower left half of rows 24-40, columns 32-48
    corners = [(32, 24), (32, 40), (48, 40)]
    triangle = shapely.Polygon([TRANSFORM * c for c in corners])
    extent = gpd.GeoDataFrame(geometry=[triangle], crs=CRS)

    result = predict_raster(model, raster_path, tmp_path, extent=extent, tile_size=7)

    with rio.open(result.outputs["proba"]) as src:
        assert (src.height, src.width) == (16, 16)
        assert src.transform * (0, 0) == TRANSFORM * (32, 24)
    proba, predicted = read_proba(result.outputs["proba"])
    row, col = np.mgrid[0:16, 0:16]
    np.testing.assert_array_equal(predicted[col < row], True)
    np.testing.assert_array_equal(predicted[col > row], False)
    window = (slice(None), slice(24, 40), slice(32, 48))
    expected = expected_proba(model, raster_data)[window]
    np.testing.assert_allclose(
        proba[:, predicted], expected[:, predicted], atol=0.5 / 254
    )


def test_extent_outside_raster(tmp_path, model, raster_path):
    extent = gpd.GeoDataFrame(geometry=[pixel_box((900, 910), (900, 910))], crs=CRS)

    with pytest.raises(ValueError, match="does not overlap"):
        predict_raster(model, raster_path, tmp_path / "out", extent=extent)

    assert not (tmp_path / "out").exists()


def test_empty_extent(tmp_path, model, raster_path):
    extent = gpd.GeoDataFrame(geometry=[], crs=CRS)

    with pytest.raises(ValueError, match="no geometry"):
        predict_raster(model, raster_path, tmp_path / "out", extent=extent)


def test_assign_crs(tmp_path, model, raster_data, raster_path):
    raster = write_raster(tmp_path / "no_crs.tif", raster_data, crs=None)

    result = predict_raster(model, raster, tmp_path / "out", assign_crs=CRS)

    with rio.open(result.outputs["proba"]) as src:
        assert src.crs == rio.CRS.from_string(CRS)
    with pytest.raises(ValueError, match="already has a CRS"):
        predict_raster(model, raster_path, tmp_path / "out", assign_crs=CRS)


class Interrupted(Exception):
    pass


def interrupt_after(monkeypatch, n_tiles):
    """Makes predict_raster fail when it has classified n_tiles"""
    calls = []

    def failing(*args):
        if len(calls) == n_tiles:
            raise Interrupted
        calls.append(1)
        return predict_array(*args)

    monkeypatch.setattr(inference, "predict_array", failing)
    return calls


def test_interrupted_run_resumes(tmp_path, monkeypatch, model, raster_path):
    run = dict(model=model, input_path=raster_path, output_dir=tmp_path / "out")
    whole = predict_raster(model, raster_path, tmp_path / "whole", tile_size=16)

    with monkeypatch.context() as patch:
        interrupt_after(patch, 4)
        with pytest.raises(Interrupted):
            predict_raster(**run, tile_size=16, workers=1)
    assert not (tmp_path / "out" / "synth_C.tif").exists()

    calls = interrupt_after(monkeypatch, 1000)
    resumed = predict_raster(**run)  # the tile size is remembered

    # 12 tiles, of which 2 are all nodata and 4 were done
    assert len(calls) == 6
    np.testing.assert_array_equal(
        read_proba(resumed.outputs["proba"])[0], read_proba(whole.outputs["proba"])[0]
    )


def test_tiles_of_another_run_are_not_reused(tmp_path, model, raster_path, raster_data):
    predict_raster(model, raster_path, tmp_path, tile_size=16, keep_tiles=True)

    with pytest.raises(FileExistsError, match="tile_size"):
        predict_raster(model, raster_path, tmp_path, tile_size=32)
    other = write_raster(tmp_path / "synth2.tif", raster_data)
    with pytest.raises(FileExistsError, match="input"):
        predict_raster(model, other, tmp_path, name="synth")

    result = predict_raster(model, raster_path, tmp_path, tile_size=32, overwrite=True)
    assert result.outputs["proba"].exists()


def test_existing_output_is_not_overwritten(tmp_path, model, raster_path):
    predict_raster(model, raster_path, tmp_path)

    with pytest.raises(FileExistsError, match="overwrite"):
        predict_raster(model, raster_path, tmp_path)
    predict_raster(model, raster_path, tmp_path, overwrite=True)


def test_overwrite_keeps_folders_it_did_not_make(tmp_path, model, raster_path):
    precious = tmp_path / "synth_tiles" / "precious.txt"
    precious.parent.mkdir()
    precious.write_text("keep")

    with pytest.raises(FileExistsError, match="manifest"):
        predict_raster(model, raster_path, tmp_path, overwrite=True)

    assert precious.exists()


def test_workers_do_not_change_the_result(tmp_path, model, raster_path):
    serial, threaded = (
        predict_raster(model, raster_path, tmp_path / str(n), tile_size=16, workers=n)
        for n in (1, 8)
    )

    np.testing.assert_array_equal(
        read_proba(serial.outputs["proba"])[0], read_proba(threaded.outputs["proba"])[0]
    )


def test_model_n_jobs_is_restored(tmp_path, monkeypatch, model, raster_path):
    model = clone(model).set_params(n_jobs=4)
    model.fit(np.eye(len(CLASSES), BANDS), CLASSES)
    seen = []

    def spy(*args):
        seen.append(args[0].estimator.n_jobs)
        return predict_array(*args)

    monkeypatch.setattr(inference, "predict_array", spy)
    predict_raster(model, raster_path, tmp_path / "tiles", tile_size=16, workers=2)

    assert set(seen) == {1}
    assert model.n_jobs == 4

    # With a single tile there is nothing to nest in
    seen.clear()
    predict_raster(model, raster_path, tmp_path / "one", workers=2)
    assert seen == [4]


def test_memory_budget_limits_tiles_and_workers():
    plan = partial(inference.plan_tiles, 9, 2, 11, tile_size=None, workers=16)

    assert plan(memory_mb=16_000) == (512, 16)
    assert plan(memory_mb=800) == (256, 16)
    tile_size, workers = plan(memory_mb=100)
    assert tile_size == 256 and workers == 4
    assert plan(memory_mb=1) == (256, 1)
