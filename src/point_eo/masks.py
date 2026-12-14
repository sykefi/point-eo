"""A mask raster that limits where points are sampled and pixels are classified.

The mask is a single band raster on the same grid as the raster that it masks
(same width, height and transform). A pixel is inside where the mask is not 0
and not nodata, so 1 means "use this pixel". The mask is read window by window
next to the raster, so that it can be as large as the raster.
"""

import logging

import numpy as np
import rasterio as rio

logger = logging.getLogger(__name__)


def check_mask_grid(src, mask_src, name: str = "the mask") -> None:
    """Raises if the mask is not a single band raster on the grid of `src`.
    Warns if the CRS differs by name but the grid is the same"""
    if mask_src.count != 1:
        raise ValueError(
            f"{name} must have one band, {mask_src.name} has {mask_src.count}"
        )
    same_shape = (mask_src.width, mask_src.height) == (src.width, src.height)
    if not same_shape or not mask_src.transform.almost_equals(src.transform):
        raise ValueError(
            f"{name} is not on the grid of {src.name}: "
            f"{mask_src.width} x {mask_src.height} pixels, origin "
            f"({mask_src.transform.c}, {mask_src.transform.f}), pixel size "
            f"{mask_src.transform.a} against {src.width} x {src.height}, "
            f"({src.transform.c}, {src.transform.f}), {src.transform.a}. "
            "Make the mask on the grid of the raster"
        )
    if mask_src.crs != src.crs:
        logger.warning(
            "%s has the CRS %s and the raster %s. The grids are the same, so the "
            "mask is used as it is",
            name,
            mask_src.crs,
            src.crs,
        )


def read_mask(mask_src, window) -> np.ndarray:
    """(y, x) boolean array of the window, True inside the mask"""
    masked = mask_src.read(1, window=window, masked=True)
    return ~np.ma.getmaskarray(masked) & (np.ma.getdata(masked) != 0)


def sample_mask(mask_src, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """True for the pixels (rows[i], cols[i]) that are inside the mask. Pixels
    outside the raster are False"""
    from point_eo.sampling import read_pixels

    values, empty = read_pixels(mask_src, rows, cols, masked=True)
    return (values[:, 0] != 0) & ~empty[:, 0]


def open_mask(src, path):
    """Opens the mask raster at `path` and checks that it fits `src`"""
    mask_src = rio.open(path)
    try:
        check_mask_grid(src, mask_src)
    except Exception:
        mask_src.close()
        raise
    return mask_src
