"""The library behind sample_raster, without the command"""

import logging

import numpy as np
import pytest
import rasterio as rio
from conftest import BANDS, HEIGHT, TRANSFORM, WIDTH, pixel_points, write_raster

import point_eo.sampling as sampling
from point_eo.postprocess import set_band_descriptions
from point_eo.sampling import read_band_names, read_pixels, sample_raster

NAMES = [f"b{i}" for i in range(BANDS)]


def test_result_has_the_table_and_the_points(tmp_path, raster_path):
    points = pixel_points(
        tmp_path / "points.gpkg", [(5, 5), (30, 5), (31, 5)], [1, 2, 3]
    )

    sampled = sample_raster(points, raster_path, target="target")

    assert sampled.dropped == 1
    assert sampled.bands == [f"band{i}" for i in range(BANDS)]
    assert list(sampled.table.columns) == ["target", *sampled.bands]
    assert list(sampled.table["target"]) == list(sampled.points["target"]) == [2, 3]
    assert "geometry" in sampled.points


def test_band_names(tmp_path, raster_path):
    points = pixel_points(tmp_path / "points.gpkg", [(30, 5)], [1])

    sampled = sample_raster(points, raster_path, target="target", band_names=NAMES)

    assert list(sampled.table.columns) == ["target", *NAMES]


def test_wrong_number_of_band_names_raises(tmp_path, raster_path):
    points = pixel_points(tmp_path / "points.gpkg", [(30, 5)], [1])

    with pytest.raises(ValueError, match="Mismatch in band names"):
        sample_raster(points, raster_path, target="target", band_names=NAMES[:2])


def test_target_named_like_a_band(tmp_path, raster_path):
    points = pixel_points(tmp_path / "points.gpkg", [(30, 5)], [1], target_name="b0")

    with pytest.raises(ValueError, match="rename_target"):
        sample_raster(points, raster_path, target="b0", band_names=NAMES)

    sampled = sample_raster(
        points, raster_path, target="b0", band_names=NAMES, rename_target="class"
    )
    assert list(sampled.table.columns) == ["class", *NAMES]
    assert sampled.target == "class"


def test_read_band_names(tmp_path):
    path = tmp_path / "names.txt"
    # Bytes: write_text would turn "\n" into "\r\n" on Windows
    path.write_bytes(b"a\r\nb\n")

    assert read_band_names(path) == ["a", "b"]


def test_set_band_descriptions(tmp_path, raster_path):
    copy = tmp_path / "copy.tif"
    copy.write_bytes(raster_path.read_bytes())

    set_band_descriptions(copy, NAMES)

    with rio.open(copy) as src:
        assert list(src.descriptions) == NAMES


def test_set_band_descriptions_wrong_count_raises(tmp_path, raster_path):
    copy = tmp_path / "copy.tif"
    copy.write_bytes(raster_path.read_bytes())

    with pytest.raises(ValueError, match="2 descriptions for 4 bands"):
        set_band_descriptions(copy, NAMES[:2])


def test_counts_of_removed_points(tmp_path, raster_path):
    # outside, nodata, one pixel with two targets, one with the same target
    pixels = [(-5, 3), (5, 5), (30, 5), (30, 5), (31, 5), (31, 5), (32, 5)]
    points = pixel_points(tmp_path / "points.gpkg", pixels, [1, 1, 1, 2, 3, 3, 4])

    sampled = sample_raster(points, raster_path, target="target", duplicates="first")

    assert list(sampled.table["target"]) == [1, 3, 4]
    assert (sampled.dropped, sampled.duplicates, sampled.conflicts) == (4, 2, 1)


def test_policies_are_checked(tmp_path, raster_path):
    points = pixel_points(tmp_path / "points.gpkg", [(30, 5)], [1])

    with pytest.raises(ValueError, match="dropna"):
        sample_raster(points, raster_path, target="target", dropna="some")
    with pytest.raises(ValueError, match="duplicates"):
        sample_raster(points, raster_path, target="target", duplicates="last")


def test_raster_without_nodata_warns(tmp_path, raster_data, caplog):
    raster = write_raster(tmp_path / "raster.tif", raster_data, nodata=None)
    points = pixel_points(tmp_path / "points.gpkg", [(30, 5)], [1])

    sample_raster(points, raster, target="target")
    assert "declares no nodata value" in caplog.text

    caplog.clear()
    sample_raster(points, raster, target="target", nodata=0)
    assert "declares no nodata value" not in caplog.text


@pytest.fixture
def tiled_path(tmp_path, raster_data):
    """The raster in 32 x 32 blocks: the last row of blocks is only 16 rows high"""
    path = tmp_path / "tiled.tif"
    with rio.open(
        path,
        "w",
        driver="GTiff",
        width=WIDTH,
        height=HEIGHT,
        count=BANDS,
        dtype=raster_data.dtype,
        crs="EPSG:32635",
        transform=TRANSFORM,
        nodata=0,
        tiled=True,
        blockxsize=32,
        blockysize=32,
    ) as dst:
        dst.write(raster_data)
    return path


@pytest.mark.parametrize("masked", [True, False])
def test_read_pixels_equals_sampling_each_point(tiled_path, masked):
    rng = np.random.default_rng(1)
    rows = rng.integers(-5, HEIGHT + 5, 300)  # some points are outside
    cols = rng.integers(-5, WIDTH + 5, 300)
    inside = (rows >= 0) & (rows < HEIGHT) & (cols >= 0) & (cols < WIDTH)
    xy = [TRANSFORM @ (c + 0.5, r + 0.5) for r, c in zip(rows, cols, strict=True)]

    with rio.open(tiled_path) as src:
        assert src.block_shapes[0] == (32, 32)
        values, empty = read_pixels(src, rows, cols, masked)
        expected = list(
            src.sample([xy[i] for i in np.flatnonzero(inside)], masked=masked)
        )

    assert np.array_equal(values[inside], np.ma.stack(expected).data)
    assert not values[~inside].any()
    if masked:
        assert np.array_equal(empty[inside], np.ma.getmaskarray(np.ma.stack(expected)))
        assert empty.any()  # the sample includes the nodata corner
    else:
        assert not empty.any()


def test_sampled_table_is_the_same_in_blocks_and_stripes(
    tmp_path, tiled_path, raster_path
):
    pixels = [(r, c) for r in range(0, HEIGHT, 5) for c in range(0, WIDTH, 7)]
    points = pixel_points(tmp_path / "points.gpkg", pixels, range(len(pixels)))

    by_blocks = sample_raster(points, tiled_path, target="target")
    by_strips = sample_raster(points, raster_path, target="target")

    assert by_blocks.table.equals(by_strips.table)
    assert by_blocks.dropped == by_strips.dropped > 0


def test_nodata_value_given_still_applies(tmp_path, tiled_path):
    # Pixel (30, 40) is 0 in band 0 only. With nodata=1 nothing in the raster is
    # nodata by value, so the nodata pixels of the corner are kept
    points = pixel_points(tmp_path / "points.gpkg", [(5, 5), (30, 40)], [1, 2])

    sampled = sample_raster(points, tiled_path, target="target", nodata=1)

    assert len(sampled.table) == 2


def test_progress_is_logged(tmp_path, tiled_path, monkeypatch, caplog):
    monkeypatch.setattr(sampling, "PROGRESS_SECONDS", 0)
    points = pixel_points(tmp_path / "points.gpkg", [(30, 30), (40, 50)], [1, 2])

    with caplog.at_level(logging.INFO, logger="point_eo"):
        sample_raster(points, tiled_path, target="target")

    text = caplog.text
    assert "Read 2 points" in text
    assert f"{WIDTH} x {HEIGHT} pixels, {BANDS} bands" in text
    assert "blocks of the raster to read" in text
    assert "% done" in text
    assert "about" in text and "left" in text
    assert "Read the points in" in text


@pytest.mark.parametrize(
    ("seconds", "text"), [(12, "12s"), (200, "3min 20s"), (3900, "1h 05min")]
)
def test_duration(seconds, text):
    assert sampling.duration(seconds) == text
