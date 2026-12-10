"""Sampling the bands of a raster at points into a training table"""

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.transform import rowcol
from rasterio.windows import Window

from point_eo.masks import open_mask, sample_mask
from point_eo.nodata import (
    check_policy,
    empty_mask,
    valid_pixels,
    warn_if_unmasked,
)

logger = logging.getLogger(__name__)

# What to do with points in the same pixel, see `resolve_duplicates`
DUPLICATES = ("error", "first", "drop_conflicts", "keep")

# Seconds between the progress messages of `read_pixels`
PROGRESS_SECONDS = 10


@dataclass
class SampledPoints:
    points: gpd.GeoDataFrame  # the rows kept, with the target and the bands
    target: str  # name of the target column, after renaming
    bands: list[str]  # names of the band columns, in raster band order
    dropped: int  # number of points that were removed, for any reason
    duplicates: int = 0  # of those, points removed because of a shared pixel
    conflicts: int = 0  # pixels where the points had different targets
    coords: pd.DataFrame | None = None  # x and y in the raster CRS, if asked for
    outside_mask: int = 0  # of the dropped, points with data but outside the mask

    @property
    def table(self) -> pd.DataFrame:
        """The training table: the target first, then the bands, then x and y if
        the coordinates were asked for"""
        table = pd.DataFrame(self.points[[self.target, *self.bands]])
        if self.coords is not None:
            table = pd.concat([table, self.coords], axis=1)
        return table


def read_band_names(path: str | Path) -> list[str]:
    """Reads band names, one per line"""
    with Path(path).open(encoding="utf-8") as f:
        return [line.strip() for line in f.read().splitlines()]


def pixel_index(gdf: gpd.GeoDataFrame, src) -> tuple[np.ndarray, np.ndarray]:
    """Row and column of the pixel of every point in an open raster. They are
    outside 0..height-1 and 0..width-1 for points outside the raster"""
    points = gdf.geometry.to_crs(src.crs)
    rows, cols = rowcol(src.transform, points.x.to_numpy(), points.y.to_numpy())
    return np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)


def duration(seconds: float) -> str:
    """Seconds as 1h 05min, 3min 20s or 12s"""
    seconds = round(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}min"
    if minutes:
        return f"{minutes}min {secs:02d}s"
    return f"{secs}s"


def read_pixels(
    src, rows: np.ndarray, cols: np.ndarray, masked: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Reads all bands of an open raster at the pixels (rows[i], cols[i]).

    Every block of the raster that has points is read once, one band at a time and
    in the order of the file. Reading each point separately (`src.sample`) reads
    the same blocks again and again when the points are not in the order of the
    raster, which is hours with a large raster over a network or a slow disk.

    Returns the values (points, bands) and a boolean array that is True where a
    band is nodata according to the mask of the raster (always False if `masked`
    is False). Points outside the raster get zeros. Progress is logged.
    """
    values = np.zeros((len(rows), src.count), dtype=src.dtypes[0])
    empty = np.zeros(values.shape, dtype=bool)
    inside = np.flatnonzero(
        (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
    )
    if not len(inside):
        return values, empty

    # Per band, the points of each block, blocks in row-major order
    plan = []
    for band in range(1, src.count + 1):
        block_height, block_width = src.block_shapes[band - 1]
        block_cols = -(-src.width // block_width)
        key = (rows[inside] // block_height) * block_cols + cols[inside] // block_width
        order = np.argsort(key, kind="stable")
        key = key[order]
        starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        ends = np.r_[starts[1:], len(key)]
        plan.append((band, inside[order], starts, ends, block_height, block_width))
    total = sum(len(item[2]) for item in plan)
    logger.info(
        "Reading %d points from %d bands: %d blocks of the raster to read",
        len(inside),
        src.count,
        total,
    )

    started = last = time.monotonic()
    done = 0
    for band, points, starts, ends, block_height, block_width in plan:
        for start, end in zip(starts, ends, strict=True):
            at = points[start:end]
            row0 = int(rows[at[0]]) // block_height * block_height
            col0 = int(cols[at[0]]) // block_width * block_width
            # rasterio has no type stubs, so ty cannot see the arguments of Window
            window = Window(
                col0,  # ty: ignore[too-many-positional-arguments]
                row0,
                min(block_width, src.width - col0),
                min(block_height, src.height - row0),
            )
            block = src.read(band, window=window, masked=masked)
            index = rows[at] - row0, cols[at] - col0
            values[at, band - 1] = np.ma.getdata(block)[index]
            if masked:
                empty[at, band - 1] = np.ma.getmaskarray(block)[index]
            done += 1
            now = time.monotonic()
            if now - last >= PROGRESS_SECONDS:
                last = now
                elapsed = now - started
                logger.info(
                    "Band %d/%d, %d%% done, %s elapsed, about %s left",
                    band,
                    src.count,
                    100 * done // total,
                    duration(elapsed),
                    duration(elapsed / done * (total - done)),
                )
    logger.info("Read the points in %s", duration(time.monotonic() - started))
    return values, empty


def sample_points(
    gdf: gpd.GeoDataFrame, src, nodata: float | None = None, dropna: str = "any"
) -> tuple[np.ndarray, np.ndarray]:
    """Samples all bands of an open raster at the points.

    The mask of the raster tells what is nodata, or the value `nodata` instead.
    Returns the values (points, bands) and a boolean array that is False for
    points outside the raster and on nodata: with dropna="any" where any band is
    nodata, with "all" where all bands are.
    """
    check_policy(dropna)
    if gdf.crs is None:
        raise ValueError("The points have no CRS")
    if src.crs is None:
        raise ValueError("The raster has no CRS")

    rows, cols = pixel_index(gdf, src)
    inside = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
    values, empty = read_pixels(src, rows, cols, masked=nodata is None)
    if nodata is not None:
        empty = empty_mask(values, nodata)
    return values, inside & valid_pixels(empty.T, dropna)


def resolve_duplicates(
    rows: np.ndarray, cols: np.ndarray, targets: pd.Series, how: str = "error"
) -> tuple[np.ndarray, int]:
    """Decides which of the points that share a pixel are kept.

    Points in one pixel are one observation, not several: left in, they would
    count twice and could end up in both the training and the test folds.

    Points in the same pixel with the same target are reduced to the first of
    them, whatever `how` is, except with "keep". If their targets differ, `how`
    decides:

    - "error": raise an exception
    - "first": keep the first point of the pixel
    - "drop_conflicts": drop all points of the pixel
    - "keep": keep every point, also those with the same target

    Returns a boolean array of the points to keep and the number of pixels with
    different targets. The first point is the first in the order of the input.
    """
    if how not in DUPLICATES:
        raise ValueError(f"duplicates must be one of {', '.join(DUPLICATES)}")
    frame = pd.DataFrame({"row": rows, "col": cols}, index=targets.index)
    frame["target"] = targets
    pixel = frame.groupby(["row", "col"])["target"]
    conflict = (pixel.transform("nunique") > 1).to_numpy()
    conflicts = int(frame.loc[conflict, ["row", "col"]].drop_duplicates().shape[0])
    if conflicts and how == "error":
        examples = []
        for (r, c), group in frame[conflict].groupby(["row", "col"]):
            if len(examples) == 5:
                examples.append("  ...")
                break
            examples.append(
                f"  row {r}, col {c}: points {', '.join(map(str, group.index))} "
                f"have targets {', '.join(map(str, group['target'].unique()))}"
            )
        raise ValueError(
            f"{conflicts} {'pixel contains' if conflicts == 1 else 'pixels contain'} "
            "points with different targets:\n"
            + "\n".join(examples)
            + "\nSet duplicates to first (keep the first point of the pixel), "
            "drop_conflicts (drop all of them) or keep (keep every point)"
        )
    keep = np.ones(len(frame), dtype=bool)
    if how == "keep":
        return keep, conflicts
    if how == "drop_conflicts":
        keep &= ~conflict
    keep &= ~frame.duplicated(["row", "col"]).to_numpy()
    return keep, conflicts


def sample_raster(
    points: str | Path | gpd.GeoDataFrame,
    raster: str | Path,
    *,
    target: str,
    rename_target: str | None = None,
    band_names: list[str] | None = None,
    nodata: float | None = None,
    dropna: str = "any",
    duplicates: str = "error",
    coords: bool = False,
    mask: str | Path | None = None,
) -> SampledPoints:
    """Samples a raster at points and keeps one point per pixel that has data.

    Points are reprojected to the CRS of the raster. The bands are named band0,
    band1, ... unless band_names is given. If a band has the same name as the
    target, rename_target is required. These points are dropped, in this order:

    - outside the raster, or on nodata: where any band is nodata, or with
      dropna="all" where all bands are (then the nodata values of the other
      bands stay in the table as if they were measurements). The mask of the
      raster tells what is nodata, or the value `nodata` instead
    - outside `mask`: a one band raster on the grid of `raster`, 1 (or any
      value but 0 and its nodata) where points are kept. Use the same mask in
      `predict_raster`, so that the model is trained where it is used
    - with a missing target or a missing (NaN) value in a band
    - in the same pixel as an earlier point with the same target. If the targets
      of points in a pixel differ, `duplicates` decides: "error" (default) raises
      an exception, "first" keeps the first point, "drop_conflicts" drops all of
      them and "keep" keeps every point, also those with the same target

    With coords the table also gets the columns x and y, the coordinates of the
    points in the CRS of the raster. They are not features: they let `analysis`
    split the data by location.
    """
    check_policy(dropna)
    if duplicates not in DUPLICATES:
        raise ValueError(f"duplicates must be one of {', '.join(DUPLICATES)}")
    gdf = gpd.read_file(points) if not isinstance(points, gpd.GeoDataFrame) else points
    if target not in gdf.columns:
        raise ValueError(
            f"No column '{target}' in the points. Columns: {', '.join(gdf.columns)}"
        )
    logger.info("Read %d points", len(gdf))
    logger.info("Sampling raster %s", raster)
    with rio.open(raster) as src:
        logger.info(
            "Raster: %d x %d pixels, %d bands, blocks %d x %d",
            src.width,
            src.height,
            src.count,
            *reversed(src.block_shapes[0]),
        )
        warn_if_unmasked(src, nodata)
        values, has_data = sample_points(gdf, src, nodata, dropna)
        rows, cols = pixel_index(gdf, src)
        outside_mask = 0
        if mask is not None:
            logger.info("Mask %s", mask)
            with open_mask(src, mask) as mask_src:
                inside = sample_mask(mask_src, rows, cols)
            outside_mask = int((has_data & ~inside).sum())
            has_data &= inside
        xy = gdf.geometry.to_crs(src.crs) if coords else None

    bands = [f"band{i}" for i in range(values.shape[1])]
    if band_names is not None:
        if len(band_names) != len(bands):
            raise ValueError(
                f"Mismatch in band names ({len(band_names)}) "
                f"and number of bands ({len(bands)})"
            )
        bands = list(band_names)

    # A band may have the same name as the target
    if target in bands and not rename_target:
        raise ValueError(
            "One of the band names is the same as the target. Set rename_target"
        )
    if rename_target:
        gdf = gdf.rename({target: rename_target}, axis=1)
        target = rename_target

    if coords and {"x", "y"} & set([*bands, target]):
        raise ValueError(
            "coords adds the columns x and y, but a band or the target is named x or y"
        )
    gdf[bands] = values

    # The same rows go to both outputs
    keep = has_data & gdf[[target, *bands]].notna().all(axis=1).to_numpy()
    if not keep.any():
        raise ValueError(
            "No points with data. Check that the points overlap the raster"
        )
    # Duplicates are decided among the points that have data, so that a point
    # on nodata cannot make a conflict
    first = int((~keep).sum())
    at = np.flatnonzero(keep)
    unique, conflicts = resolve_duplicates(
        rows[at], cols[at], gdf[target].iloc[at], duplicates
    )
    keep[at[~unique]] = False
    duplicates_removed = int((~unique).sum())
    if first:
        logger.info(
            "Dropped %d of %d points: outside the raster, on nodata (%s band), "
            "outside the mask (%d) or with a missing target",
            first,
            len(keep),
            dropna,
            outside_mask,
        )
    if conflicts or duplicates_removed:
        logger.info(
            "Removed %d points that share a pixel with another point, in %d pixels "
            "with different targets (duplicates=%s)",
            duplicates_removed,
            conflicts,
            duplicates,
        )
    return SampledPoints(
        points=gdf.loc[keep].reset_index(drop=True),
        target=target,
        bands=bands,
        dropped=int((~keep).sum()),
        duplicates=duplicates_removed,
        conflicts=conflicts,
        outside_mask=outside_mask,
        coords=(
            pd.DataFrame({"x": xy.x, "y": xy.y}).loc[keep].reset_index(drop=True)
            if xy is not None
            else None
        ),
    )
