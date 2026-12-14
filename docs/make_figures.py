"""Draws the figures of `demo.md` from the demo data and the outputs of the demo run.

Run the commands of `demo.md` first (with `--class_table data/demo_classes.csv`
and `--block_size 5000` in `analysis`), then

    pixi run python docs/make_figures.py --analysis test_project/analysis/<run> ^
        --predictions test_project/predictions

The figures are drawn with matplotlib, not QGIS, so they can be made again.
"""

import argparse
import json
import shutil
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio as rio
from matplotlib.patches import Patch

ROOT = Path(__file__).parent.parent
STEP = 3  # the maps are drawn at a third of the resolution of the raster
CLASS_STEP = 2  # the class map compresses well and has a legend
LEGEND = 150  # height of the legend of the class map, in pixels


def save(fig, path: Path) -> None:
    fig.savefig(path, dpi=100, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Wrote", path)


def map_figure(width_px: int, height_px: int):
    fig = plt.figure(figsize=(width_px / 100, height_px / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    return fig, ax


def source_data(raster: Path, points: Path, out: Path) -> None:
    """SWIR, NIR and red as a false colour image, with the points"""
    with rio.open(raster) as src:
        bands = [src.descriptions.index(b) + 1 for b in ("B11", "B08", "B04")]
        data = src.read(bands, out_shape=(3, src.height // STEP, src.width // STEP))
        transform = src.transform * src.transform.scale(STEP, STEP)
        crs = src.crs
    image = data.astype("float32")
    for i in range(3):
        low, high = np.percentile(image[i][image[i] > 0], (2, 98))
        image[i] = np.clip((image[i] - low) / (high - low), 0, 1)
    fig, ax = map_figure(image.shape[2], image.shape[1])
    ax.imshow(image.transpose(1, 2, 0), interpolation="nearest")
    gdf = gpd.read_file(points).to_crs(crs)
    cols, rows = ~transform * (gdf.geometry.x.to_numpy(), gdf.geometry.y.to_numpy())
    ax.scatter(cols, rows, s=26, c="#ff9966", edgecolors="black", linewidths=0.7)
    ax.set_xlim(0, image.shape[2])
    ax.set_ylim(image.shape[1], 0)
    save(fig, out)


def probability(proba: Path, class_name: str, out: Path) -> None:
    with rio.open(proba) as src:
        band = src.descriptions.index(class_name) + 1
        data = src.read(band, out_shape=(src.height // STEP, src.width // STEP))
        nodata = src.nodata
    image = np.ma.masked_equal(data, nodata) / (nodata - 1)
    fig, ax = map_figure(data.shape[1], data.shape[0])
    ax.imshow(image, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    save(fig, out)


def class_map(classes: Path, out: Path) -> None:
    """The class raster with its own colour table, and a legend of the labels"""
    with rio.open(classes) as src:
        data = src.read(1)[::CLASS_STEP, ::CLASS_STEP]
        colormap = src.colormap(1)
        labels = {int(k): v for k, v in json.loads(src.tags(1)["CLASS_NAMES"]).items()}
        nodata = src.nodata
    rgb = np.zeros((*data.shape, 3), dtype="uint8") + 255
    for code in labels:
        rgb[data == code] = colormap[code][:3]
    rgb[data == nodata] = 255
    height, width = data.shape
    fig = plt.figure(figsize=(width / 100, (height + LEGEND) / 100), dpi=100)
    ax = fig.add_axes([0, LEGEND / (height + LEGEND), 1, height / (height + LEGEND)])
    ax.imshow(rgb, interpolation="nearest")
    ax.set_axis_off()
    handles = [
        Patch(
            facecolor=np.array(colormap[code][:3]) / 255,
            edgecolor="black",
            label=f"{code}  {labels[code]}",
        )
        for code in sorted(labels)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9)
    save(fig, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--analysis", type=Path, required=True, help="Run folder of analysis"
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument(
        "--raster", type=Path, default=ROOT / "data/s2_2018_lataseno.tif"
    )
    parser.add_argument("--points", type=Path, default=ROOT / "data/points_clc.geojson")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/images")
    args = parser.parse_args()

    for source, target in [
        ("metrics.png", "02_classification.png"),
        ("confusion.png", "03_confusion.png"),
        ("permutation_importance.png", "04_permutation.png"),
    ]:
        shutil.copy(args.analysis / source, args.out / target)
    source_data(args.raster, args.points, args.out / "01_source_data.png")
    (proba,) = args.predictions.glob("*_C.tif")
    (classes,) = args.predictions.glob("*_S.tif")
    probability(proba, "23", args.out / "05_classification_out.png")
    probability(proba, "32", args.out / "05_32_moors_and_heathland.png")
    class_map(classes, args.out / "06_final_S.png")


if __name__ == "__main__":
    main()
