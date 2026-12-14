"""Synthetic fixtures.

The raster has three classes in vertical stripes. Band values are the class
index and band number plus noise that makes neighbouring classes overlap, so
that predictions differ from pixel to pixel and misplaced pixels show up.
The top left corner is nodata (0 in all bands). With `TILE_SIZE` it covers
some prediction tiles completely and others partly.

The raster CRS is deliberately not that of the demo data (EPSG:3067).
"""

import pickle

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import rasterio as rio
from rasterio.transform import from_origin
from sklearn.ensemble import RandomForestClassifier

from point_eo import cli
from point_eo.sampling import SampledPoints

WIDTH, HEIGHT, BANDS = 64, 48, 4
PIXEL_SIZE = 10
TILE_SIZE = 16
CRS = "EPSG:32635"
TRANSFORM = from_origin(500_000, 7_600_000, PIXEL_SIZE, PIXEL_SIZE)
CLASSES = [11, 22, 33]
NODATA_ROWS, NODATA_COLS = slice(0, 20), slice(0, 36)

# A CSV says nothing about its columns: what analysis needs for one with a column
# target and no coordinates
CSV_ARGS = ("--target", "target", "--features", "*", "--cv", "random")
# Spatial blocks small enough for the synthetic raster (640 x 480 m)
BLOCK_ARGS = ("--block_size", "100")


def run_cli(*argv):
    cli.main([str(a) for a in argv])


def write_raster(path, data, crs=CRS, nodata=0):
    with rio.open(
        path,
        "w",
        driver="GTiff",
        width=data.shape[2],
        height=data.shape[1],
        count=data.shape[0],
        dtype=data.dtype,
        crs=crs,
        transform=TRANSFORM,
        nodata=nodata,
    ) as dst:
        dst.write(data)
    return path


def pixel_points(path, pixels, targets, crs=CRS, target_name="target"):
    """Writes points at the centres of the (row, col) pixels, reprojected to crs"""
    rows, cols = np.array(pixels).T
    x, y = TRANSFORM * (cols + 0.5, rows + 0.5)
    gdf = gpd.GeoDataFrame(
        {target_name: list(targets)}, geometry=gpd.points_from_xy(x, y), crs=CRS
    )
    gdf.to_crs(crs).to_file(path)
    return path


def save_samples(path, table, *, target="target", bands=None, crs=CRS):
    """Writes a table as a GeoPackage of sample_raster, the rows at random places
    of the raster"""
    rng = np.random.default_rng(3)
    cols, rows = rng.uniform(0, WIDTH, len(table)), rng.uniform(0, HEIGHT, len(table))
    x, y = TRANSFORM * (cols, rows)
    points = gpd.GeoDataFrame(
        table.reset_index(drop=True), geometry=gpd.points_from_xy(x, y), crs=CRS
    ).to_crs(crs)
    bands = bands or [c for c in table.columns if c.startswith("band")]
    return SampledPoints(points, target, list(bands), dropped=0).save(path)


def class_index():
    """Class index of every pixel"""
    return np.broadcast_to(np.arange(WIDTH) * len(CLASSES) // WIDTH, (HEIGHT, WIDTH))


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="session")
def raster_data():
    rng = np.random.default_rng(0)
    data = (
        1000 * (class_index() + 1)
        + 100 * np.arange(BANDS)[:, None, None]
        + rng.integers(-800, 800, (BANDS, HEIGHT, WIDTH))
    ).astype("uint16")
    data[:, NODATA_ROWS, NODATA_COLS] = 0
    data[0, 30, 40] = 0  # nodata in one band only: nodata with dropna="any"
    return data


@pytest.fixture(scope="session")
def valid(raster_data):
    """Pixels without nodata in any band, the default policy"""
    return ~(raster_data == 0).any(axis=0)


@pytest.fixture(scope="session")
def valid_all(raster_data):
    """Pixels that are not nodata in all bands, dropna="all" """
    return ~(raster_data == 0).all(axis=0)


@pytest.fixture(scope="session")
def raster_path(tmp_path_factory, raster_data):
    return write_raster(tmp_path_factory.mktemp("raster") / "synth.tif", raster_data)


@pytest.fixture(scope="session")
def training_table(raster_data, valid):
    """Same layout as the output of sample_raster: target first"""
    rng = np.random.default_rng(1)
    rows, cols = np.nonzero(valid)
    pick = rng.choice(len(rows), 200, replace=False)
    rows, cols = rows[pick], cols[pick]
    df = pd.DataFrame(
        raster_data[:, rows, cols].T, columns=[f"band{i}" for i in range(BANDS)]
    )
    df.insert(0, "target", np.array(CLASSES)[class_index()[rows, cols]])
    return df


@pytest.fixture(scope="session")
def model(training_table):
    return RandomForestClassifier(n_estimators=10, random_state=0).fit(
        training_table.iloc[:, 1:].to_numpy(), training_table["target"].to_numpy()
    )


@pytest.fixture(scope="session")
def model_path(tmp_path_factory, model):
    path = tmp_path_factory.mktemp("model") / "synth_model.pkl"
    path.write_bytes(pickle.dumps(model))
    return path


@pytest.fixture(scope="session")
def sample_pixels(valid):
    """(row, col) of points on valid pixels, all at different pixels"""
    pixels = [(r, c) for r in range(2, HEIGHT, 7) for c in range(1, WIDTH, 9)]
    pixels = [p for p in pixels if valid[p]]
    return pixels
