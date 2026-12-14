"""Times predict_raster with different numbers of workers and tile sizes.

    pixi run python benchmarks/benchmark_predict.py
    pixi run python benchmarks/benchmark_predict.py --repeat 4 --striped

Without --raster and --model it uses the demo raster and a 100-tree random
forest trained on the demo points. Each run is a separate process, so that the
peak memory (Linux and macOS only) is its own.
"""

import argparse
import json
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio as rio
from sklearn.ensemble import RandomForestClassifier

from point_eo.inference import predict_raster

DATA = Path(__file__).parent.parent / "data"


def train_demo_model(raster, path):
    points = gpd.read_file(DATA / "points_clc.geojson")
    with rio.open(raster) as src:
        points = points.to_crs(src.crs)
        coords = zip(points.geometry.x, points.geometry.y, strict=True)
        samples = np.ma.stack(list(src.sample(coords, masked=True)))
    keep = ~np.ma.getmaskarray(samples).all(axis=1)
    model = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)
    model.fit(samples.data[keep], points["corine"].astype(str).to_numpy()[keep])
    path.write_bytes(pickle.dumps(model))


def make_input(raster, path, repeat, striped):
    """The raster repeated repeat x repeat times, tiled or in one-row strips"""
    with rio.open(raster) as src:
        profile = src.profile
        data = np.tile(src.read(), (1, repeat, repeat))
    profile.update(width=data.shape[2], height=data.shape[1], compress="deflate")
    for key in ("tiled", "blockxsize", "blockysize"):
        profile.pop(key, None)
    if striped:
        profile.update(tiled=False, blockysize=1)
    else:
        profile.update(tiled=True, blockxsize=512, blockysize=512)
    with rio.open(path, "w", **profile) as dst:
        dst.write(data)


def run_once(config):
    start = time.perf_counter()
    predict_raster(
        config["model"],
        config["raster"],
        config["out"],
        workers=config["workers"],
        tile_size=config["tile_size"],
        memory_mb=config["memory_mb"],
        overwrite=True,
    )
    result = {"seconds": time.perf_counter() - start, "peak_mb": None}
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result["peak_mb"] = peak / (1024**2 if sys.platform == "darwin" else 1024)
    except ImportError:
        pass
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raster", type=Path, default=DATA / "s2_2018_lataseno.tif")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--tile_size", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--memory_mb", type=int, default=64_000)
    parser.add_argument("--repeat", type=int, default=1, help="enlarge the raster")
    parser.add_argument("--striped", action="store_true", help="use a striped copy")
    parser.add_argument("--run_once", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.raster.exists():
        parser.error(
            f"{args.raster} does not exist: "
            "run `pixi run demo-data` for the demo raster"
        )
    if args.run_once:
        return run_once(json.loads(args.run_once))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        raster = args.raster
        model = args.model
        if model is None:
            model = tmp / "model.pkl"
            train_demo_model(raster, model)
        if args.repeat > 1 or args.striped:
            raster = tmp / "input.tif"
            make_input(args.raster, raster, args.repeat, args.striped)
        with rio.open(raster) as src:
            print(
                f"{src.width} x {src.height}, {src.count} bands, {src.block_shapes[0]}"
            )

        print("tile_size  workers  seconds  peak MB")
        for tile_size in args.tile_size:
            for workers in args.workers:
                config = dict(
                    model=str(model),
                    raster=str(raster),
                    out=str(tmp / "out"),
                    workers=workers,
                    tile_size=tile_size,
                    memory_mb=args.memory_mb,
                )
                output = subprocess.run(
                    [sys.executable, __file__, "--run_once", json.dumps(config)],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                result = json.loads(output.splitlines()[-1])
                peak = result["peak_mb"]
                print(
                    f"{tile_size:9}  {workers:7}  {result['seconds']:7.1f}  "
                    f"{'' if peak is None else round(peak):>7}"
                )


if __name__ == "__main__":
    main()
