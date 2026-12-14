"""Recreates the demo raster `s2_2018_lataseno.tif` from the public service.

The raster is the window of the Syke Sentinel-2 reflectance mosaic of summer 2018
(Paituli STAC collection `syke_sentinel2_reflectance_mosaics_2017_2021_at_fmi`,
item `S2R_2018su`, CC BY 4.0, contains modified Copernicus Sentinel data) that
covers the area of the demo points. Nothing is masked: the mosaic has data outside
Finland too. Only the window is downloaded (44 MB).

    pixi run demo-data
    python data/make_demo_raster.py                          # without pixi
    python data/make_demo_raster.py --out other.tif --overwrite

The raster is not in the repository. An existing file is left alone unless
`--overwrite` is given, so the command can be repeated. Needs a network
connection, and only rasterio and numpy.
"""

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import from_bounds

STAC = "https://paituli.csc.fi/geoserver/ogc/stac/v1"
COLLECTION = "syke_sentinel2_reflectance_mosaics_2017_2021_at_fmi"
ITEM = "S2R_2018su"
BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B11", "B12"]
# xmin, ymin, xmax, ymax in EPSG:3067, on the 10 m grid of the mosaic
BOUNDS = (297470.0, 7602130.0, 319690.0, 7620250.0)
NODATA = 0
HERE = Path(__file__).parent


def asset_urls() -> dict[str, str]:
    url = f"{STAC}/collections/{COLLECTION}/items/{ITEM}"
    with urllib.request.urlopen(url, timeout=60) as response:
        assets = json.load(response)["assets"]
    return {band: assets[band]["href"] for band in BANDS}


def make(out: Path) -> None:
    urls = asset_urls()
    data = []
    for band in BANDS:
        print(f"Reading {band}")
        with rasterio.open(urls[band]) as src:
            window = from_bounds(*BOUNDS, transform=src.transform)
            window = window.round_offsets().round_lengths()
            transform = src.window_transform(window)
            if src.crs.to_epsg() != 3067 or tuple(src.res) != (10.0, 10.0):
                raise RuntimeError(f"{band} is not a 10 m EPSG:3067 raster")
            if (transform.c, transform.f) != (BOUNDS[0], BOUNDS[3]):
                raise RuntimeError(f"{band}: the window is not at the demo bounds")
            values = src.read(1, window=window)
            if src.nodata is not None:
                values[values == src.nodata] = NODATA
            data.append(values)

    profile = dict(
        driver="GTiff",
        dtype="uint16",
        count=len(BANDS),
        height=data[0].shape[0],
        width=data[0].shape[1],
        crs="EPSG:3067",
        transform=transform,
        nodata=NODATA,
        tiled=True,
        blockxsize=512,
        blockysize=512,
        compress="deflate",
        predictor=2,
        interleave="pixel",
    )
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(np.stack(data))
        for i, band in enumerate(BANDS, start=1):
            dst.set_band_description(i, band)
        dst.update_tags(
            source=f"Syke Sentinel-2 mosaic {ITEM} (Paituli STAC, CC BY 4.0)",
        )
    print(f"Wrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=HERE / "s2_2018_lataseno.tif")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.out.exists() and not args.overwrite:
        print(f"{args.out} exists, use --overwrite to download it again")
    else:
        make(args.out)
