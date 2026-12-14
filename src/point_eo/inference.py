"""Pixel classification of arrays and rasters.

A pixel is classified independently of its neighbours. A pixel is nodata when
any of its bands is, or with `dropna="all"` only when all are (see `nodata`).
"""

import hashlib
import json
import logging
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio as rio
import shapely
from joblib import cpu_count
from rasterio.features import geometry_mask
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
from tqdm import tqdm

from point_eo.masks import check_mask_grid, read_mask
from point_eo.model import (
    ModelBundle,
    as_bundle,
    default_band_numbers,
    load_model,
    model_name,
)
from point_eo.nodata import (
    check_policy,
    empty_mask,
    valid_pixels,
    warn_if_unmasked,
)
from point_eo.postprocess import (
    Product,
    class_array,
    class_entries,
    class_product,
    cog_writer,
    probability_product,
    quantize,
    write_class_files,
)
from point_eo.sampling import SampledPoints

logger = logging.getLogger(__name__)

# Bump when tiles written by an older version cannot be reused
TILE_FORMAT = 4

OUTPUTS = ("proba", "class", "confidence")


def valid_mask(data: np.ndarray, nodata: float, dropna: str = "any") -> np.ndarray:
    """(y, x) mask of a (bands, y, x) array, False where the pixel is nodata:
    where any band is, or with dropna="all" where all bands are"""
    return valid_pixels(empty_mask(data, nodata), dropna)


def predict_array(
    model, data: np.ndarray, valid: np.ndarray | None = None
) -> np.ndarray:
    """Class probabilities of every pixel.

    Args:
        model: a `ModelBundle`, or a fitted classifier with `predict_proba`
        data: (bands, y, x): the bands of the features of the model, in their
            order. From all the bands of a raster they are picked with
            `ModelBundle.check_bands`
        valid: (y, x) mask of the pixels to classify, all of them if None

    Returns:
        float32 (classes, y, x), classes in the order of `model.classes`.
        NaN where `valid` is False.
    """
    data = np.asarray(data)
    if data.ndim != 3:
        raise ValueError(f"Expected a (bands, y, x) array, got shape {data.shape}")
    bundle = as_bundle(model)
    if bundle.n_features is not None and bundle.n_features != data.shape[0]:
        raise ValueError(
            f"The model expects {bundle.n_features} bands, but the data has "
            f"{data.shape[0]}"
        )

    if valid is None:
        valid = np.ones(data.shape[1:], dtype=bool)
    else:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != data.shape[1:]:
            raise ValueError(
                f"The mask has shape {valid.shape}, the data {data.shape[1:]}"
            )

    proba = np.full((len(bundle.classes), *data.shape[1:]), np.nan, dtype=np.float32)
    if valid.any():
        proba[:, valid] = bundle.estimator.predict_proba(data[:, valid].T).T
    return proba


def feature_columns(bundle: ModelBundle, sampled: SampledPoints) -> list[str]:
    """The columns of the sampled points to give the model, in its feature order.

    A model with feature names gets the columns of those names, so the order of
    the bands in the points does not matter and extra bands are left out.
    Features with default names (band0, band1, ...) that the points do not have
    are taken by band number, and a model without names gets all the bands in
    raster order (see `ModelBundle.check_bands`).
    """
    names = bundle.feature_names
    if names is not None and all(n in sampled.bands for n in names):
        return list(names)
    if names is None or default_band_numbers(names) is not None:
        numbers = bundle.check_bands(len(sampled.bands), sampled.descriptions)
        return [sampled.bands[i - 1] for i in numbers]
    missing = [n for n in names if n not in sampled.bands]
    raise ValueError(
        f"The model has features that the sampled points do not: "
        f"{', '.join(missing)}. The points have: {', '.join(sampled.bands)}. "
        f"Give sample_raster the same band_names as in training"
    )


def predict_points(model, sampled: SampledPoints) -> gpd.GeoDataFrame:
    """Predicts the points of `sample_raster`, for example a validation set.

    Args:
        model: a `ModelBundle`, a path to a pickle or a fitted classifier with
            `predict_proba`
        sampled: the result of `sample_raster`. The features are taken by name
            if the model knows them (see `feature_columns`), so sample the
            validation points with the `band_names` of the training points.

    Returns:
        A GeoDataFrame of the sampled points with the columns `predicted` (the
        most probable class), `confidence` (its probability) and
        `proba_<class>` for every class, in the order of `model.classes`. The
        values are the same as `predict_raster` gives for the pixels, before
        they are scaled to integers.
    """
    bundle = (
        load_model(model)[0] if isinstance(model, (str, Path)) else as_bundle(model)
    )
    points = sampled.points
    new = [
        "predicted",
        "confidence",
        *(f"proba_{c}" for c in bundle.classes),
    ]
    clash = [c for c in new if c in points.columns]
    if clash:
        raise ValueError(f"The points already have the columns {', '.join(clash)}")

    columns = feature_columns(bundle, sampled)
    proba = bundle.estimator.predict_proba(sampled.table[columns].to_numpy())
    result = pd.DataFrame(proba, columns=new[2:], index=points.index).astype("float32")
    result.insert(0, "confidence", proba.max(axis=1).astype("float32"))
    result.insert(0, "predicted", np.array(bundle.classes)[proba.argmax(axis=1)])
    return gpd.GeoDataFrame(pd.concat([points, result], axis=1), crs=points.crs)


def make_window(col_off: int, row_off: int, width: int, height: int) -> Window:
    # rasterio has no type stubs, so the checker cannot see the arguments of Window
    return Window(col_off, row_off, width, height)  # ty: ignore[too-many-positional-arguments]


def tile_windows(width: int, height: int, tile_size: int) -> list[Window]:
    return [
        make_window(col, row, min(tile_size, width - col), min(tile_size, height - row))
        for row in range(0, height, tile_size)
        for col in range(0, width, tile_size)
    ]


def read_window(
    src,
    window: Window,
    nodata: float | None,
    dropna: str = "any",
    indexes: list[int] | None = None,
):
    """Data and valid mask of the bands `indexes` (numbers from 1, all if None).
    `nodata` overrides the mask of the raster"""
    if nodata is None:
        masked = src.read(indexes, window=window, masked=True)
        return masked.data, valid_pixels(np.ma.getmaskarray(masked), dropna)
    data = src.read(indexes, window=window)
    return data, valid_mask(data, nodata, dropna)


def read_extent(extent, raster_crs) -> shapely.Geometry:
    """Union of the extent (path or GeoDataFrame) in the CRS of the raster"""
    if isinstance(extent, (str, Path)):
        extent = gpd.read_file(extent)
    if extent.crs is None:
        raise ValueError("The extent has no CRS")
    if raster_crs is None:
        raise ValueError("The raster has no CRS, so the extent cannot be placed on it")
    geometry = extent.to_crs(raster_crs).geometry.union_all()
    if geometry.is_empty:
        raise ValueError("The extent has no geometry")
    return geometry


def extent_window(geometry, transform, width: int, height: int) -> Window | None:
    """The part of the raster with pixel centres within the bounds of geometry"""
    minx, miny, maxx, maxy = geometry.bounds
    corners = [~transform * (x, y) for x in (minx, maxx) for y in (miny, maxy)]
    cols, rows = zip(*corners, strict=True)
    col0 = max(int(np.ceil(min(cols) - 0.5)), 0)
    row0 = max(int(np.ceil(min(rows) - 0.5)), 0)
    col1 = min(int(np.floor(max(cols) - 0.5)) + 1, width)
    row1 = min(int(np.floor(max(rows) - 0.5)) + 1, height)
    if col1 <= col0 or row1 <= row0:
        return None
    return make_window(col0, row0, col1 - col0, row1 - row0)


def window_polygon(window: Window, transform) -> shapely.Polygon:
    col0, row0 = window.col_off, window.row_off
    col1, row1 = col0 + window.width, row0 + window.height
    corners = [(col0, row0), (col1, row0), (col1, row1), (col0, row1)]
    return shapely.Polygon([transform * corner for corner in corners])


@dataclass
class PredictionResult:
    outputs: dict[str, Path]  # "proba", "class", "confidence" -> raster
    tiles_dir: Path | None  # None unless the tiles were kept


def tile_path(tiles_dir: Path, product: Product, window: Window) -> Path:
    return tiles_dir / f"{product.suffix}_{window.row_off:07d}_{window.col_off:07d}.tif"


def write_atomically(
    path: Path, data: np.ndarray, product: Product, grid: dict
) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with rio.open(temporary, "w", **product.profile(grid)) as dst:
        product.describe(dst)
        dst.write(data)
    Path(temporary).replace(path)


def merge_tiles(
    tiles_dir: Path,
    windows: list[Window],
    product: Product,
    grid: dict,
    out_path: Path,
    threads: int = 1,
) -> None:
    """Joins the tiles into a Cloud Optimized GeoTIFF. Missing tiles are nodata"""
    with cog_writer(
        out_path, product, grid, temporary_dir=tiles_dir, threads=threads
    ) as dst:
        for window in windows:
            path = tile_path(tiles_dir, product, window)
            if path.exists():
                with rio.open(path) as src:
                    dst.write(src.read(), window=window)


def read_manifest(tiles_dir: Path) -> dict | None:
    try:
        return json.loads((tiles_dir / "manifest.json").read_text())
    except FileNotFoundError:
        return None


def remove_tiles(tiles_dir: Path) -> None:
    """Deletes a tile folder, but only one that predict_raster has made"""
    if read_manifest(tiles_dir) is None and any(tiles_dir.iterdir()):
        raise FileExistsError(
            f"{tiles_dir} has no manifest.json, so it is not deleted. Remove it by hand"
        )
    shutil.rmtree(tiles_dir)


def prepare_tiles_dir(
    tiles_dir: Path, manifest: dict, out_paths: list[Path], overwrite: bool
) -> None:
    """Creates the tile folder, or checks that its tiles can be reused"""
    if tiles_dir.exists() and overwrite:
        remove_tiles(tiles_dir)

    if tiles_dir.exists():
        previous = read_manifest(tiles_dir)
        if previous is None:
            raise FileExistsError(f"{tiles_dir} exists and has no manifest.json")
        changed = sorted(
            key
            for key in manifest.keys() | previous.keys()
            if manifest.get(key) != previous.get(key)
        )
        if changed:
            raise FileExistsError(
                f"{tiles_dir} holds tiles of a run with a different "
                f"{', '.join(changed)}. "
                "Use overwrite (--overwrite) to start again, or another output folder"
            )
        logger.info("Resuming from %s", tiles_dir)
        return

    existing = [str(path) for path in out_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"{', '.join(existing)} already exists. Use overwrite (--overwrite)"
        )
    tiles_dir.mkdir(parents=True)
    (tiles_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def plan_tiles(
    bands: int,
    itemsize: int,
    classes: int,
    *,
    tile_size: int | None,
    workers: int,
    memory_mb: int,
) -> tuple[int, int]:
    """Tile size and number of workers that fit in the memory budget.

    Every worker holds one tile: the input, a float32 copy of it in the model,
    and the float64 probabilities and their intermediates.
    """
    bytes_per_pixel = bands * (itemsize + 4) + classes * 24 + 16
    budget = memory_mb * 1024**2
    if tile_size is None:
        side = int((budget / workers / bytes_per_pixel) ** 0.5)
        tile_size = min(max(side // 256 * 256, 256), 512)
    fits = max(1, budget // (tile_size**2 * bytes_per_pixel))
    return tile_size, min(workers, fits)


@contextmanager
def single_threaded(model):
    """Sets the n_jobs of the model to 1, so that it does not nest in the workers"""
    params = model.get_params() if hasattr(model, "get_params") else {}
    changed = {
        key: value
        for key, value in params.items()
        if key.split("__")[-1] == "n_jobs" and value not in (None, 1)
    }
    if changed:
        model.set_params(**dict.fromkeys(changed, 1))
    try:
        yield
    finally:
        if changed:
            model.set_params(**changed)


@contextmanager
def per_thread_dataset(path):
    """Function that returns a dataset of its own to each thread that calls it"""
    local = threading.local()
    opened = []

    def dataset():
        if not hasattr(local, "src"):
            local.src = rio.open(path)
            opened.append(local.src)
        return local.src

    try:
        yield dataset
    finally:
        for src in opened:
            src.close()


def predict_raster(
    model,
    input_path: str | Path,
    output_dir: str | Path,
    *,
    extent=None,
    mask: str | Path | None = None,
    outputs: tuple[str, ...] = OUTPUTS,
    class_table: str | Path | None = None,
    bands: list[int] | None = None,
    tile_size: int | None = None,
    workers: int | None = None,
    memory_mb: int = 4096,
    bit_depth: int = 8,
    nodata: float | None = None,
    dropna: str = "any",
    assign_crs=None,
    name: str | None = None,
    overwrite: bool = False,
    keep_tiles: bool = False,
    progress: bool = False,
) -> PredictionResult:
    """Writes class probabilities, classes and confidence of a raster.

    The raster is classified tile by tile. A run that was interrupted continues
    from the finished tiles when called again with the same inputs.

    Args:
        model: path to a pickled `ModelBundle` (as written by `analysis`) or
            classifier, or a bundle or fitted classifier with `predict_proba`
        input_path: raster with the bands of the training data. Which ones are
            read is up to the model, see `ModelBundle.check_bands`, and nodata is
            judged on those
        output_dir: folder for the outputs and, during the run, the tiles
        extent: path or GeoDataFrame, only pixels with their centre inside are
            classified and the output is cropped to its bounds
        mask: path to a one band raster on the grid of the input, only pixels
            where it is not 0 (and not nodata) are classified, and it is read
            before the input: a tile with no pixels inside is not read at all.
            Combines with `extent`. Use the one that selected the training points
        outputs: which of "proba", "class" and "confidence" to write
        class_table: CSV with the columns code,name[,label][,color] for the class
            raster, instead of the table of the model. Without either, classes are
            numbered from 1
        bands: the raster bands to read, numbers from 1 in the order of the
            features of the model. Default: found by `ModelBundle.check_bands`
        tile_size: side of the tiles in pixels, chosen from workers and memory_mb
            if not given
        workers: tiles classified at the same time, default the number of CPUs
        memory_mb: approximate memory for the tiles being classified, not
            counting the model and the GDAL cache. Limits the number of workers
        bit_depth: 8 or 16 bit probabilities
        nodata: value that marks nodata, instead of the mask of the raster
        dropna: "any" (default): a pixel is nodata when any band is, "all": only
            when all bands are, and the other nodata values are used as data
        assign_crs: CRS of the output, only for rasters without one
        name: start of the output file names, default `<input>__<model>`, where
            <model> is the file name of the model, or for `model.pkl` (as written
            by `analysis`) the name of its folder
        overwrite: discard earlier outputs and tiles
        keep_tiles: do not delete the tiles after joining them
        progress: show a progress bar

    The outputs are Cloud Optimized GeoTIFFs with the grid of the input:

    - `<name>_C.tif`: probabilities, one band per class in the order of
      `model.classes` and named after it, scaled to 0..1 by the band scale
    - `<name>_S.tif`: code of the most probable class, with `<name>_classes.csv`
      and the QGIS style `<name>_S.qml`
    - `<name>_M.tif`: its probability, scaled like the probabilities
    """
    check_policy(dropna)
    if workers is None:
        workers = cpu_count()
    threads = workers  # for compressing the outputs, not limited by memory
    if not outputs or set(outputs) - set(OUTPUTS):
        raise ValueError(f"outputs must be some of {OUTPUTS}, not {outputs}")
    for option, value in [
        ("tile_size", tile_size),
        ("workers", workers),
        ("memory_mb", memory_mb),
    ]:
        if value is not None and value < 1:
            raise ValueError(f"{option} must be positive, not {value}")
    if name is None:
        name = Path(input_path).stem
        if isinstance(model, (str, Path)):
            name = f"{name}__{model_name(model)}"
    bundle, model_hash = load_model(model)
    classes = bundle.classes
    table = bundle.class_table if class_table is None else class_table
    out_dir = Path(output_dir)
    tiles_dir = out_dir / f"{name}_tiles"

    products = {
        "proba": probability_product("C", classes, bit_depth),
        "class": class_product(class_entries(classes, table)),
        "confidence": probability_product("M", ["confidence"], bit_depth),
    }
    products = {key: products[key] for key in OUTPUTS if key in outputs}
    out_paths = {key: out_dir / f"{name}_{p.suffix}.tif" for key, p in products.items()}

    with rio.open(input_path) as src:
        indexes = bundle.check_bands(src.count, src.descriptions, bands)
        warn_if_unmasked(src, nodata)
        if mask is not None:
            with rio.open(mask) as mask_src:
                check_mask_grid(src, mask_src)
        crs = src.crs
        if assign_crs is not None:
            if crs is not None:
                raise ValueError(f"The raster already has a CRS ({crs})")
            crs = rio.CRS.from_user_input(assign_crs)
        elif crs is None:
            logger.warning("%s has no CRS, and neither will the outputs", input_path)

        geometry = None
        crop = make_window(0, 0, src.width, src.height)
        if extent is not None:
            geometry = read_extent(extent, crs)
            crop = extent_window(geometry, src.transform, src.width, src.height)
            if crop is None:
                raise ValueError("The extent does not overlap the raster")
        grid = dict(
            crs=crs,
            transform=window_transform(crop, src.transform),
            width=crop.width,
            height=crop.height,
        )

        if tile_size is None and not overwrite:
            previous = read_manifest(tiles_dir)
            tile_size = previous["tile_size"] if previous else None
        tile_size, workers = plan_tiles(
            len(indexes),
            np.dtype(src.dtypes[0]).itemsize,
            len(classes),
            tile_size=tile_size,
            workers=workers,
            memory_mb=memory_mb,
        )
        logger.info("Tiles of %d pixels, %d workers", tile_size, workers)

        # Windows of the output. Those outside the extent are never read
        windows = tile_windows(crop.width, crop.height, tile_size)
        if geometry is not None:
            shapely.prepare(geometry)
            windows = [
                w
                for w in windows
                if geometry.intersects(window_polygon(w, grid["transform"]))
            ]

        input_file = Path(input_path)
        stat = input_file.stat() if input_file.exists() else None
        mask_file = None if mask is None else Path(mask)
        mask_stat = None if mask_file is None else mask_file.stat()
        manifest = {
            "tile_format": TILE_FORMAT,
            "input": str(input_file.resolve()) if stat else str(input_path),
            "input_size": stat.st_size if stat else None,
            "input_modified": stat.st_mtime_ns if stat else None,
            "model": model_hash,
            "extent": None
            if geometry is None
            else hashlib.sha256(shapely.to_wkb(geometry)).hexdigest(),
            "mask": None
            if mask_file is None or mask_stat is None
            else [str(mask_file.resolve()), mask_stat.st_size, mask_stat.st_mtime_ns],
            "tile_size": tile_size,
            "bands": indexes,
            "bit_depth": bit_depth,
            "nodata": None if nodata is None else str(float(nodata)),
            "dropna": dropna,
            "crs": None if crs is None else crs.to_string(),
            "outputs": list(products),
            "classes": classes,
            # as JSON reads it back, to compare with an earlier run
            "class_table": json.loads(
                json.dumps(getattr(products.get("class"), "classes", None))
            ),
        }
        prepare_tiles_dir(tiles_dir, manifest, list(out_paths.values()), overwrite)

    todo = [
        w
        for w in windows
        if not all(tile_path(tiles_dir, p, w).exists() for p in products.values())
    ]

    with (
        per_thread_dataset(input_path) as dataset,
        per_thread_dataset(mask if mask is not None else input_path) as mask_dataset,
    ):

        def classify(window: Window) -> None:
            source = make_window(
                crop.col_off + window.col_off,
                crop.row_off + window.row_off,
                window.width,
                window.height,
            )
            inside = None
            if mask is not None:
                # The mask is read first: most tiles may have nothing to classify
                inside = read_mask(mask_dataset(), source)
                if not inside.any():
                    return
            data, valid = read_window(dataset(), source, nodata, dropna, indexes)
            if inside is not None:
                valid &= inside
            transform = window_transform(window, grid["transform"])
            if geometry is not None:
                valid &= geometry_mask(
                    [geometry],
                    out_shape=valid.shape,
                    transform=transform,
                    invert=True,
                )
            if not valid.any():
                return
            proba = predict_array(bundle, data, valid)
            arrays = {}
            if "proba" in products:
                arrays["proba"] = quantize(proba, bit_depth)
            if "class" in products:
                arrays["class"] = class_array(proba, valid, products["class"])
            if "confidence" in products:
                arrays["confidence"] = quantize(proba.max(axis=0), bit_depth)[None]
            tile_grid = dict(
                crs=crs, transform=transform, width=window.width, height=window.height
            )
            for key, product in products.items():
                path = tile_path(tiles_dir, product, window)
                write_atomically(path, arrays[key], product, tile_grid)

        # With a single thread the model can use its own parallelism.
        # `map` cancels the remaining tiles if one of them fails
        pool_size = max(1, min(workers, len(todo)))
        n_jobs = single_threaded(bundle.estimator) if pool_size > 1 else nullcontext()
        with n_jobs, ThreadPoolExecutor(pool_size) as pool:
            for _ in tqdm(
                pool.map(classify, todo),
                total=len(windows),
                initial=len(windows) - len(todo),
                disable=not progress,
            ):
                pass

    first = next(iter(products.values()))
    if not any(tile_path(tiles_dir, first, w).exists() for w in windows):
        remove_tiles(tiles_dir)
        raise RuntimeError(
            f"No valid pixels in {input_path} within the area to classify"
        )

    for key, product in products.items():
        merge_tiles(tiles_dir, windows, product, grid, out_paths[key], threads)
    if "class" in products:
        write_class_files(
            out_paths["class"],
            out_dir / f"{name}_classes.csv",
            products["class"].entries,
        )

    if not keep_tiles:
        remove_tiles(tiles_dir)
        return PredictionResult(out_paths, None)
    return PredictionResult(out_paths, tiles_dir)
