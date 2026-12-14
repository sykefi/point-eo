import geopandas as gpd
import pandas as pd
import pytest
from conftest import BANDS, pixel_points, run_cli, write_raster

BAND_COLUMNS = [f"band{i}" for i in range(BANDS)]


def sample(points, raster, out_folder, *extra):
    run_cli(
        "sample_raster",
        "--points",
        points,
        "--input_raster",
        raster,
        "--target",
        "target",
        "--out_folder",
        out_folder,
        *extra,
    )
    return read_output(out_folder)


def read_output(out_folder):
    """The attribute table of the GeoPackage that was written"""
    (path,) = out_folder.glob("*.gpkg")
    return pd.DataFrame(gpd.read_file(path).drop(columns="geometry"))


def test_sampled_values(tmp_path, raster_path, raster_data, sample_pixels):
    targets = range(len(sample_pixels))
    points = pixel_points(tmp_path / "points.gpkg", sample_pixels, targets)

    df = sample(points, raster_path, tmp_path / "out")

    assert list(df.columns) == ["target", *BAND_COLUMNS]
    assert list(df["target"]) == list(targets)
    expected = [raster_data[:, r, c] for r, c in sample_pixels]
    assert (df[BAND_COLUMNS].to_numpy() == expected).all()


def test_points_are_reprojected(tmp_path, raster_path, sample_pixels):
    targets = range(len(sample_pixels))
    native = pixel_points(tmp_path / "native.gpkg", sample_pixels, targets)
    lonlat = pixel_points(
        tmp_path / "lonlat.gpkg", sample_pixels, targets, crs="EPSG:4326"
    )

    expected = sample(native, raster_path, tmp_path / "native")
    df = sample(lonlat, raster_path, tmp_path / "lonlat")

    pd.testing.assert_frame_equal(df, expected)


def test_points_without_data_are_dropped(tmp_path, raster_path):
    outside = [(-5, 3), (3, 100)]
    nodata = [(5, 5), (19, 35)]
    inside = [(30, 5), (5, 50)]
    pixels = outside + nodata + inside
    points = pixel_points(tmp_path / "points.gpkg", pixels, range(len(pixels)))

    df = sample(points, raster_path, tmp_path / "out")

    assert list(df["target"]) == [4, 5]


def test_points_without_crs_raise(tmp_path, raster_path):
    points = pixel_points(tmp_path / "points.shp", [(30, 5)], [1])
    points.with_suffix(".prj").unlink()

    with pytest.raises(ValueError, match="CRS"):
        sample(points, raster_path, tmp_path / "out")


def test_no_points_with_data_raises(tmp_path, raster_path):
    points = pixel_points(tmp_path / "points.gpkg", [(5, 5)], [1])

    with pytest.raises(ValueError, match="No points with data"):
        sample(points, raster_path, tmp_path / "out")


PARTIAL = (30, 40)  # nodata in band 0 only
NODATA = (5, 5)  # nodata in all bands


def test_partial_nodata_is_dropped_by_default(tmp_path, raster_path):
    points = pixel_points(
        tmp_path / "points.gpkg", [PARTIAL, NODATA, (30, 5)], [1, 2, 3]
    )

    df = sample(points, raster_path, tmp_path / "out")

    assert list(df["target"]) == [3]


def test_dropna_all_keeps_partial_nodata_as_data(tmp_path, raster_path):
    points = pixel_points(
        tmp_path / "points.gpkg", [PARTIAL, NODATA, (30, 5)], [1, 2, 3]
    )

    df = sample(points, raster_path, tmp_path / "out", "--dropna", "all")

    assert list(df["target"]) == [1, 3]
    assert df.loc[0, "band0"] == 0


def test_unknown_dropna_is_rejected(tmp_path, raster_path):
    points = pixel_points(tmp_path / "points.gpkg", [(30, 5)], [1])

    with pytest.raises(SystemExit):
        sample(points, raster_path, tmp_path / "out", "--dropna", "some")


@pytest.mark.parametrize("value", [0, 7])
def test_nodata_value_replaces_the_one_of_the_raster(tmp_path, raster_data, value):
    data = raster_data.copy()
    data[:, 30, 5] = value
    data[0, 31, 5] = value  # one band only
    raster = write_raster(tmp_path / "raster.tif", data, nodata=None)
    points = pixel_points(
        tmp_path / "points.gpkg", [(30, 5), (31, 5), (30, 6)], [1, 2, 3]
    )

    df = sample(points, raster, tmp_path / "out", "--nodata", value)
    assert list(df["target"]) == [3]

    df = sample(points, raster, tmp_path / "all", "--nodata", value, "--dropna", "all")
    assert list(df["target"]) == [2, 3]


def test_nodata_value_does_not_let_points_outside_the_raster_through(
    tmp_path, raster_path
):
    points = pixel_points(tmp_path / "points.gpkg", [(-5, 3), (30, 5)], [1, 2])

    df = sample(points, raster_path, tmp_path / "out", "--nodata", 7)

    assert list(df["target"]) == [2]


def test_dots_in_file_names_are_kept(tmp_path, raster_data):
    raster = write_raster(tmp_path / "s2.v2.tif", raster_data)
    points = pixel_points(tmp_path / "field.2024.gpkg", [(30, 5)], [1])

    sample(points, raster, tmp_path / "out")

    assert (tmp_path / "out" / "s2.v2__field.2024__target.gpkg").exists()


def test_missing_target_column_raises(tmp_path, raster_path):
    points = pixel_points(tmp_path / "points.gpkg", [(30, 5)], [1], target_name="other")

    with pytest.raises(ValueError, match="No column 'target'"):
        sample(points, raster_path, tmp_path / "out")


# Points in the same pixel


def shared_pixel_points(tmp_path, targets):
    """Points at (30, 5), (30, 5), (31, 5) and (32, 5) with the targets"""
    pixels = [(30, 5), (30, 5), (31, 5), (32, 5)]
    return pixel_points(tmp_path / "points.gpkg", pixels, targets)


def test_points_with_the_same_target_in_a_pixel_are_reduced_to_one(
    tmp_path, raster_path
):
    points = shared_pixel_points(tmp_path, [1, 1, 2, 3])

    df = sample(points, raster_path, tmp_path / "out")

    assert list(df["target"]) == [1, 2, 3]


def test_conflicting_targets_in_a_pixel_raise(tmp_path, raster_path):
    points = shared_pixel_points(tmp_path, [1, 2, 3, 3])

    with pytest.raises(
        ValueError, match=r"(?s)1 pixel contains.*row 30, col 5.*points 0, 1"
    ):
        sample(points, raster_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("how", "expected"),
    [("first", [1, 3, 4]), ("drop_conflicts", [3, 4]), ("keep", [1, 2, 3, 4])],
)
def test_duplicates_option_decides_conflicts(tmp_path, raster_path, how, expected):
    points = shared_pixel_points(tmp_path, [1, 2, 3, 4])

    df = sample(points, raster_path, tmp_path / "out", "--duplicates", how)

    assert list(df["target"]) == expected


def test_keep_keeps_equal_duplicates_too(tmp_path, raster_path):
    points = shared_pixel_points(tmp_path, [1, 1, 2, 3])

    df = sample(points, raster_path, tmp_path / "out", "--duplicates", "keep")

    assert list(df["target"]) == [1, 1, 2, 3]


def test_points_without_data_cause_no_conflict(tmp_path, raster_path):
    # Two points in the nodata pixel (5, 5) with different targets, and one with
    # a missing target next to a point in the same pixel (30, 5)
    pixels = [(5, 5), (5, 5), (30, 5), (30, 5)]
    points = pixel_points(tmp_path / "points.gpkg", pixels, [1, 2, 3, None])

    df = sample(points, raster_path, tmp_path / "out")

    assert list(df["target"]) == [3]


def test_unknown_duplicates_is_rejected(tmp_path, raster_path):
    points = shared_pixel_points(tmp_path, [1, 1, 2, 3])

    with pytest.raises(SystemExit):
        sample(points, raster_path, tmp_path / "out", "--duplicates", "last")
