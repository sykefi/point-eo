"""Behaviour of the `predict` command.

Only the `predict` helper depends on the command line and the output format.
"""

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pytest
import rasterio as rio
import shapely
from conftest import (
    BANDS,
    CLASSES,
    CRS,
    HEIGHT,
    TILE_SIZE,
    TRANSFORM,
    WIDTH,
    run_cli,
    write_raster,
)


@dataclass
class Prediction:
    proba: np.ndarray  # (classes, y, x), 0..1
    valid: np.ndarray  # (y, x), False where the output is nodata
    transform: rio.Affine
    crs: rio.CRS


def predict(model_path, raster_path, out_folder, *extra, tile_size=TILE_SIZE):
    run_cli(
        "predict",
        "--model",
        model_path,
        "--input_raster",
        raster_path,
        "--tile_size",
        tile_size,
        "--out_folder",
        out_folder,
        "--verbose",
        0,
        *extra,
    )
    (path,) = out_folder.glob("*_C.tif")
    with rio.open(path) as src:
        data = src.read()
        valid = ~(data == src.nodata).all(axis=0)
        return Prediction(data * src.scales[0], valid, src.transform, src.crs)


def expected_proba(model, raster_data):
    pixels = raster_data.reshape(BANDS, -1).T
    return model.predict_proba(pixels).T.reshape(len(CLASSES), HEIGHT, WIDTH)


def test_prediction_runs(tmp_path, model_path, raster_path):
    prediction = predict(model_path, raster_path, tmp_path / "out")

    assert prediction.proba.shape[0] == len(CLASSES)


def test_same_grid_as_input(tmp_path, model_path, raster_path):
    prediction = predict(model_path, raster_path, tmp_path / "out")

    assert prediction.proba.shape == (len(CLASSES), HEIGHT, WIDTH)
    assert prediction.transform == TRANSFORM
    assert prediction.crs == rio.CRS.from_string(CRS)


def test_nodata_stays_nodata(tmp_path, model_path, raster_path, valid):
    prediction = predict(model_path, raster_path, tmp_path / "out")

    np.testing.assert_array_equal(prediction.valid, valid)


def test_partial_nodata_pixel_follows_the_policy(
    tmp_path, model_path, raster_path, valid, valid_all
):
    assert (valid_all & ~valid).sum() == 1  # nodata in one band only: (30, 40)

    default = predict(model_path, raster_path, tmp_path / "any")
    all_bands = predict(model_path, raster_path, tmp_path / "all", "--dropna", "all")

    np.testing.assert_array_equal(default.valid, valid)
    np.testing.assert_array_equal(all_bands.valid, valid_all)


def test_nodata_value_follows_the_policy(tmp_path, model_path, raster_path, valid):
    # The raster declares 0; a different value marks nothing in the data
    none = predict(model_path, raster_path, tmp_path / "none", "--nodata", 7)
    zero = predict(model_path, raster_path, tmp_path / "zero", "--nodata", 0)

    assert none.valid.all()
    np.testing.assert_array_equal(zero.valid, valid)


def test_a_changed_policy_does_not_reuse_tiles(tmp_path, model_path, raster_path):
    out = tmp_path / "out"
    predict(model_path, raster_path, out, "--keep_tiles")

    with pytest.raises(FileExistsError, match="different dropna"):
        predict(model_path, raster_path, out, "--dropna", "all")


def test_valid_pixels_match_the_model(
    tmp_path, model, model_path, raster_path, raster_data, valid
):
    prediction = predict(model_path, raster_path, tmp_path / "out")

    expected = expected_proba(model, raster_data)
    assert prediction.proba.shape == expected.shape
    np.testing.assert_allclose(
        prediction.proba[:, valid], expected[:, valid], atol=1 / 255
    )


def test_result_does_not_depend_on_tile_size(tmp_path, model_path, raster_path):
    small = predict(model_path, raster_path, tmp_path / "small")
    large = predict(model_path, raster_path, tmp_path / "large", tile_size=1000)

    np.testing.assert_array_equal(small.proba, large.proba)


def test_wrong_band_count_raises(tmp_path, model_path, raster_data):
    raster = write_raster(tmp_path / "three_bands.tif", raster_data[:3])

    with pytest.raises(ValueError, match="band"):
        predict(model_path, raster, tmp_path / "out")

    # Nothing is left behind to block the next run
    assert not (tmp_path / "out").exists()


def test_raster_without_data_raises(tmp_path, model_path, raster_data):
    raster = write_raster(tmp_path / "empty.tif", raster_data * 0)

    with pytest.raises(RuntimeError, match="No valid pixels"):
        predict(model_path, raster, tmp_path / "out")


def test_command_line_options(tmp_path, model_path, raster_path):
    predict(
        model_path,
        raster_path,
        tmp_path / "out",
        "--outputs",
        "proba, confidence",
        "--workers",
        2,
        "--memory_mb",
        100,
        "--bit_depth",
        16,
        "--nodata",
        0,
        "--keep_tiles",
    )

    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert names == [
        "synth__synth_model_C.tif",
        "synth__synth_model_M.tif",
        "synth__synth_model_tiles",
    ]


@pytest.mark.parametrize("flag", ["--cell_size", "--cell_buffer", "--crs"])
def test_removed_flags_are_rejected(tmp_path, model_path, raster_path, flag):
    with pytest.raises(SystemExit):
        predict(model_path, raster_path, tmp_path / "out", flag, 1)


def write_extent(path, rows, cols, crs):
    """Polygon covering the given pixel range, in crs"""
    (x0, y0), (x1, y1) = TRANSFORM * (cols[0], rows[0]), TRANSFORM * (cols[1], rows[1])
    extent = gpd.GeoSeries([shapely.box(x0, y1, x1, y0)], crs=CRS)
    extent.to_crs(crs).to_file(path)
    return path


def test_extent_is_reprojected(tmp_path, model_path, raster_path):
    area = {"rows": (36, 40), "cols": (52, 56)}
    native = write_extent(tmp_path / "native.gpkg", **area, crs=CRS)
    lonlat = write_extent(tmp_path / "lonlat.gpkg", **area, crs="EPSG:4326")

    expected = predict(model_path, raster_path, tmp_path / "a", "--extent", native)
    result = predict(model_path, raster_path, tmp_path / "b", "--extent", lonlat)

    assert expected.proba.shape[1:] != (HEIGHT, WIDTH)
    assert result.transform == expected.transform
    np.testing.assert_array_equal(result.proba, expected.proba)


def test_extent_outside_raster_raises(tmp_path, model_path, raster_path):
    extent = write_extent(tmp_path / "far.gpkg", (900, 910), (900, 910), crs=CRS)

    with pytest.raises(ValueError, match="does not overlap"):
        predict(model_path, raster_path, tmp_path / "out", "--extent", extent)

    assert not (tmp_path / "out").exists()
