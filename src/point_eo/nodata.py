"""What counts as nodata when a pixel has several bands.

A classifier needs a value in every band, so a pixel where only some bands are
nodata is a real case at the edges of mosaics and in cloud masked composites.
Two policies, named like `how` of `pandas.DataFrame.dropna`:

- `any` (default): a pixel is nodata when any band is nodata
- `all`: a pixel is nodata only when all its bands are. The nodata values of the
  other bands are then used as if they were measurements
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)

POLICIES = ("any", "all")


def check_policy(dropna: str) -> str:
    if dropna not in POLICIES:
        raise ValueError(f"dropna must be one of {', '.join(POLICIES)}, not {dropna!r}")
    return dropna


def empty_mask(data: np.ndarray, nodata: float) -> np.ndarray:
    """True where `data` equals the nodata value, which may be NaN"""
    return np.isnan(data) if np.isnan(nodata) else data == nodata


def valid_pixels(empty: np.ndarray, dropna: str = "any") -> np.ndarray:
    """Pixels (or points) with data, from `empty` (bands, ...), True where a band
    is nodata"""
    check_policy(dropna)
    return ~(empty.any(axis=0) if dropna == "any" else empty.all(axis=0))


def warn_if_unmasked(src, nodata: float | None) -> None:
    """Warns about an open raster that has no nodata value or mask, when no
    `nodata` value is given: then no pixel is nodata"""
    from rasterio.enums import MaskFlags

    if nodata is None and all(
        flags == [MaskFlags.all_valid] for flags in src.mask_flag_enums
    ):
        logger.warning(
            "%s declares no nodata value, so no pixel is nodata. If it has one, "
            "give it with nodata",
            src.name,
        )
