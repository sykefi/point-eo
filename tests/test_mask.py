"""A mask raster limits where points are sampled and pixels are classified"""

import logging

import numpy as np
import pytest
import rasterio as rio
from conftest import (
    CRS,
    HEIGHT,
    TILE_SIZE,
    TRANSFORM,
    WIDTH,
    pixel_points,
    run_cli,
    write_raster,
)

from point_eo import inference
from point_eo.inference import predict_raster
from point_eo.sampling import sample_raster

MASK_COLS = 32  # the mask is 1 in the columns before this one


@pytest.fixture
def mask_data():
    data = np.zeros((1, HEIGHT, WIDTH), dtype="uint8")
    data[:, :, :MASK_COLS] = 1
    return data


@pytest.fixture
def mask_path(tmp_path, mask_data):
    return write_raster(tmp_path / "mask.tif", mask_data, nodata=None)


def read_valid(path):
    with rio.open(path) as src:
        data = src.read()
        return ~(data == src.nodata).all(axis=0)


def test_only_pixels_inside_the_mask_are_classified(
    tmp_path, model, raster_path, mask_path, valid
):
    result = predict_raster(
        model, raster_path, tmp_path, mask=mask_path, tile_size=TILE_SIZE
    )

    expected = valid.copy()
    expected[:, MASK_COLS:] = False
    np.testing.assert_array_equal(read_valid(result.outputs["proba"]), expected)


def test_the_values_are_those_of_the_unmasked_run(
    tmp_path, model, raster_path, mask_path
):
    whole = predict_raster(model, raster_path, tmp_path / "whole", tile_size=TILE_SIZE)
    masked = predict_raster(
        model, raster_path, tmp_path / "masked", mask=mask_path, tile_size=TILE_SIZE
    )

    with rio.open(whole.outputs["class"]) as a, rio.open(masked.outputs["class"]) as b:
        whole_classes, masked_classes = a.read(1), b.read(1)
    inside = masked_classes != b.nodata
    assert inside.any()
    np.testing.assert_array_equal(masked_classes[inside], whole_classes[inside])


def test_tiles_without_mask_pixels_are_not_read(
    tmp_path, monkeypatch, model, raster_path
):
    # One pixel in the mask: only the tile of that pixel has data to read
    data = np.zeros((1, HEIGHT, WIDTH), dtype="uint8")
    data[0, 40, 50] = 1
    mask = write_raster(tmp_path / "one.tif", data, nodata=None)
    reads = []
    original = inference.read_window
    monkeypatch.setattr(
        inference, "read_window", lambda *a, **k: reads.append(1) or original(*a, **k)
    )

    result = predict_raster(
        model, input_path=raster_path, output_dir=tmp_path / "out",
        mask=mask, tile_size=TILE_SIZE, workers=1,
    )  # fmt: skip

    assert len(reads) == 1
    assert read_valid(result.outputs["proba"]).sum() == 1


def test_mask_and_extent_are_combined(tmp_path, model, raster_path, mask_path):
    import geopandas as gpd
    import shapely

    # Rows 24-40, columns 16-48: the mask keeps the columns before 32
    box = shapely.box(*(TRANSFORM * (16, 40)), *(TRANSFORM * (48, 24)))
    extent = gpd.GeoDataFrame(geometry=[box], crs=CRS)

    result = predict_raster(
        model, raster_path, tmp_path, extent=extent, mask=mask_path, tile_size=8
    )

    valid = read_valid(result.outputs["proba"])
    assert valid.shape == (16, 32)
    assert not valid[:, 16:].any()  # outside the mask
    assert valid[:, :16].any()


def test_a_mask_with_nodata_is_outside_where_it_is_nodata(
    tmp_path, model, raster_path, mask_data
):
    # All ones, but the columns from MASK_COLS are the nodata value 7
    data = np.ones_like(mask_data)
    data[:, :, MASK_COLS:] = 7
    mask = write_raster(tmp_path / "nodata_mask.tif", data, nodata=7)

    result = predict_raster(model, raster_path, tmp_path, mask=mask)

    assert not read_valid(result.outputs["proba"])[:, MASK_COLS:].any()


def test_a_mask_on_another_grid_is_an_error(tmp_path, model, raster_path):
    other = write_raster(
        tmp_path / "small.tif",
        np.ones((1, HEIGHT // 2, WIDTH // 2), "uint8"),
        nodata=None,
    )

    with pytest.raises(ValueError, match="not on the grid"):
        predict_raster(model, raster_path, tmp_path, mask=other)


def test_a_mask_with_several_bands_is_an_error(tmp_path, model, raster_path):
    many = write_raster(
        tmp_path / "many.tif", np.ones((2, HEIGHT, WIDTH), "uint8"), nodata=None
    )

    with pytest.raises(ValueError, match="one band"):
        predict_raster(model, raster_path, tmp_path, mask=many)


def test_the_same_grid_under_another_crs_name_is_used_with_a_warning(
    tmp_path, caplog, model, raster_path, mask_data
):
    renamed = write_raster(
        tmp_path / "renamed.tif", mask_data, crs="EPSG:25835", nodata=None
    )

    with caplog.at_level(logging.WARNING):
        predict_raster(model, raster_path, tmp_path, mask=renamed)

    assert "same" in caplog.text


def test_tiles_of_another_mask_are_not_reused(
    tmp_path, model, raster_path, mask_path, mask_data
):
    predict_raster(
        model, raster_path, tmp_path, mask=mask_path, tile_size=16, keep_tiles=True
    )
    other = write_raster(tmp_path / "other.tif", 1 - mask_data, nodata=None)

    with pytest.raises(FileExistsError, match="mask"):
        predict_raster(model, raster_path, tmp_path, mask=other, tile_size=16)
    with pytest.raises(FileExistsError, match="mask"):
        predict_raster(model, raster_path, tmp_path, tile_size=16)


def test_a_mask_that_excludes_everything_is_an_error(
    tmp_path, model, raster_path, mask_data
):
    empty = write_raster(tmp_path / "empty.tif", 0 * mask_data, nodata=None)

    with pytest.raises(RuntimeError, match="No valid pixels"):
        predict_raster(model, raster_path, tmp_path, mask=empty)


# sample_raster


def test_points_outside_the_mask_are_dropped(
    tmp_path, raster_path, mask_path, sample_pixels
):
    targets = list(range(len(sample_pixels)))
    points = pixel_points(tmp_path / "points.gpkg", sample_pixels, targets)
    outside = [p for p in sample_pixels if p[1] >= MASK_COLS]
    assert outside and len(outside) < len(sample_pixels)

    sampled = sample_raster(points, raster_path, target="target", mask=mask_path)

    assert len(sampled.points) == len(sample_pixels) - len(outside)
    assert sampled.outside_mask == len(outside)
    assert sampled.dropped == len(outside)
    cols = [c for (_, c), _ in zip(sample_pixels, targets, strict=True)]
    kept = [t for c, t in zip(cols, targets, strict=True) if c < MASK_COLS]
    assert list(sampled.points["target"]) == kept


def test_points_outside_the_mask_do_not_make_duplicates_conflict(
    tmp_path, raster_path, mask_path
):
    # Two points in one pixel outside the mask with different targets: dropped,
    # not an error. Two inside the mask with different targets still are
    inside, outside = (25, 5), (25, 40)
    points = pixel_points(tmp_path / "points.gpkg", [outside, outside], [1, 2])
    sample_raster(points, raster_path, target="target", mask=None, duplicates="first")
    with pytest.raises(ValueError, match="different targets"):
        sample_raster(points, raster_path, target="target", mask=None)

    # a valid point inside, so that something is left
    both = pixel_points(tmp_path / "both.gpkg", [outside, outside, inside], [1, 2, 3])
    sampled = sample_raster(both, raster_path, target="target", mask=mask_path)

    assert list(sampled.points["target"]) == [3]


def test_sample_mask_on_another_grid_is_an_error(tmp_path, raster_path, sample_pixels):
    other = write_raster(
        tmp_path / "small.tif",
        np.ones((1, HEIGHT // 2, WIDTH // 2), "uint8"),
        nodata=None,
    )
    points = pixel_points(
        tmp_path / "points.gpkg", sample_pixels, [1] * len(sample_pixels)
    )

    with pytest.raises(ValueError, match="not on the grid"):
        sample_raster(points, raster_path, target="target", mask=other)


# commands


def test_commands_take_a_mask(
    tmp_path, model_path, raster_path, mask_path, sample_pixels, valid, capsys
):
    points = pixel_points(
        tmp_path / "points.gpkg", sample_pixels, list(range(len(sample_pixels)))
    )
    run_cli(
        "sample_raster",
        "--points", points,
        "--input_raster", raster_path,
        "--target", "target",
        "--mask", mask_path,
        "--out_folder", tmp_path / "sampled",
    )  # fmt: skip
    assert "outside the mask" in capsys.readouterr().out

    run_cli(
        "predict",
        "--model", model_path,
        "--input_raster", raster_path,
        "--mask", mask_path,
        "--tile_size", TILE_SIZE,
        "--out_folder", tmp_path / "out",
        "--verbose", 0,
    )  # fmt: skip
    (proba,) = (tmp_path / "out").glob("*_C.tif")
    expected = valid.copy()
    expected[:, MASK_COLS:] = False
    np.testing.assert_array_equal(read_valid(proba), expected)
