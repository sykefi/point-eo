"""Training tables: a target column, feature columns and optional extra columns"""

import json
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import pandas as pd

# Layer metadata of the GeoPackage that `sample_raster` writes: the target column,
# the band columns in the order of the raster (a JSON list), and the band
# descriptions of the raster itself (a JSON list, null for a band without one)
TARGET_KEY = "point_eo_target"
BANDS_KEY = "point_eo_bands"
DESCRIPTIONS_KEY = "point_eo_descriptions"


@dataclass
class TrainingTable:
    features: pd.DataFrame
    target: pd.Series  # class labels as strings
    # Columns that are neither target nor features (coordinates, groups): only
    # used to split the data in cross-validation
    extra: pd.DataFrame | None = None
    # Raster band number (from 1) of each feature, None for a feature that is not
    # a sampled band. None if the bands are not known (CSV)
    feature_bands: list[int | None] | None = None
    # Band descriptions of all bands of the sampled raster, None if not known
    raster_descriptions: list[str | None] | None = None
    crs: Any = None  # pyproj CRS of the coordinates in extra, if they were read

    @property
    def feature_names(self) -> list[str]:
        return [str(c) for c in self.features.columns]


def default_feature_names(n: int) -> list[str]:
    """The names `sample_raster` gives the bands of a raster that does not name
    them"""
    return [f"band{i}" for i in range(n)]


def is_geopackage(path: str | Path) -> bool:
    return Path(path).suffix.lower() == ".gpkg"


def read_geopackage(path: Path):
    """The layer with the points of a GeoPackage, and its metadata"""
    import geopandas as gpd
    import pyogrio

    layers = pyogrio.list_layers(path)
    # tables without geometry (such as QGIS styles) are not the data
    names = [str(name) for name, kind in layers if kind is not None]
    names = names or [str(name) for name, _ in layers]
    if len(names) != 1:
        raise ValueError(
            f"{path} must have one layer, but it has {len(names)}: {', '.join(names)}"
        )
    info = pyogrio.read_info(path, layer=names[0])
    frame = gpd.read_file(path, layer=names[0], engine="pyogrio")
    return frame, info.get("layer_metadata") or {}


def point_coordinates(frame, path: Path) -> pd.DataFrame:
    """The columns x and y of the point geometries of a GeoDataFrame"""
    geometry = getattr(frame, "geometry", None)
    if geometry is None:
        raise ValueError(f"{path} has no geometry, so it has no coordinates")
    if geometry.isna().any() or geometry.is_empty.any():
        raise ValueError(f"{path} has rows without a geometry")
    if not (geometry.geom_type == "Point").all():
        raise ValueError(f"The geometries of {path} are not all points")
    return pd.DataFrame({"x": geometry.x, "y": geometry.y})


def match_features(
    names: list[str], columns: list[str], excluded: set[str]
) -> tuple[list[str], list[str]]:
    """The columns that names ask for, and the names that match none.

    A name is a column, or else a pattern (`fnmatch`, case sensitive) that
    matches columns in the order of the table. Patterns leave out the columns of
    `excluded`. A column is listed once.
    """
    matched: dict[str, None] = {}  # keeps the order, drops repeats
    missing = []
    for name in names:
        if name in columns:
            matched[name] = None
            continue
        found = [c for c in columns if c not in excluded and fnmatchcase(c, name)]
        matched.update(dict.fromkeys(found))
        if not found:
            missing.append(name)
    return list(matched), missing


def read_table(
    path: str | Path,
    *,
    target: str | None = None,
    features: list[str] | None = None,
    extra: list[str] | None = None,
    coordinates: bool = False,
    separator: str = ",",
    decimal: str = ".",
) -> TrainingTable:
    """Reads a GeoPackage or a CSV into a target, features and extra columns.

    A GeoPackage that `sample_raster` wrote says which column is the target and
    which are the bands, and these are the defaults of `target` and `features`.
    For a CSV, or a GeoPackage without that metadata, both are required.
    `features` are column names or patterns such as `B*`, see `match_features`.
    `extra` names columns that are kept separately (coordinates, groups) and are
    not features. With `coordinates` the columns x and y of the point geometries
    of a GeoPackage are added to them.

    Class labels are strings, also when they are numbers. A missing target, a
    missing column and a feature that is not a number are errors.
    """
    path = Path(path)
    if path.suffix.lower() in (".shp", ".geojson"):
        raise ValueError(
            f"{path} is not a GeoPackage or a CSV file. sample_raster writes a "
            f"GeoPackage"
        )
    metadata: dict = {}
    crs = xy = None
    if is_geopackage(path):
        hint = ""
        frame, metadata = read_geopackage(path)
        geometry = getattr(frame, "active_geometry_name", None)
        df = pd.DataFrame(frame)
        if geometry in df.columns:
            df = df.drop(columns=geometry)
        if coordinates:
            xy = point_coordinates(frame, path)
            crs = frame.crs
    else:
        if coordinates:
            raise ValueError(f"{path} is a CSV file: it has no geometry")
        hint = (
            f" Check the separator and decimal arguments "
            f"(separator={separator!r}, decimal={decimal!r})"
        )
        try:
            df = pd.read_csv(path, sep=separator, decimal=decimal)
        except pd.errors.ParserError as error:
            raise ValueError(f"Cannot read {path}: {error}.{hint}") from error
        if df.shape[1] < 2:
            raise ValueError(f"{path} has only one column.{hint}")

    columns = [str(c) for c in df.columns]
    df.columns = pd.Index(columns)
    bands = json.loads(metadata[BANDS_KEY]) if BANDS_KEY in metadata else None
    target = metadata.get(TARGET_KEY) if target is None else target
    extra = list(extra or [])
    if target is None or (features is None and bands is None):
        raise ValueError(
            f"{path} does not say which column is the target and which are features "
            f"(a CSV, or a GeoPackage that sample_raster did not write or that was "
            f"saved again): give target and features (--target, --features). "
            f"Columns: {', '.join(columns)}.{hint}"
        )

    def missing_columns(role: str, names: list[str], note: str = "") -> ValueError:
        return ValueError(
            f"No {role} column {', '.join(names)} in {path}{note}. "
            f"Columns: {', '.join(columns)}.{hint}"
        )

    if target not in columns:
        raise missing_columns("target", [target])
    missing = [n for n in extra if n not in columns]
    if missing:
        raise missing_columns(
            "extra", missing, " (used to split the data in cross-validation)"
        )
    if target in extra:
        raise ValueError(f"The target column {target} cannot also be used to split")
    if features is None:
        assert bands is not None  # checked above
        features = [b for b in bands if b != target and b not in extra]
        missing = [n for n in features if n not in columns]
    else:
        features, missing = match_features(features, columns, {target, *extra})
        features = [f for f in features if f not in extra]
    if missing:
        raise missing_columns("feature", missing)
    if target in features:
        raise ValueError(f"The target column {target} is listed as a feature")
    if not features:
        raise ValueError(f"No feature columns in {path}.{hint}")

    y = df[target]
    if y.isna().any():
        raise ValueError(
            f"{y.isna().sum()} rows have no value in the target column {target}"
        )
    text = [
        str(name)
        for name, column in df[features].items()
        if not pd.api.types.is_numeric_dtype(column)
    ]
    if text:
        raise ValueError(
            f"Feature columns that are not numbers: {', '.join(text)}.{hint}"
        )
    kept = df[extra] if extra else None
    if xy is not None:
        xy.index = df.index
        kept = (
            xy
            if kept is None
            else pd.concat([kept.drop(columns=xy.columns, errors="ignore"), xy], axis=1)
        )
    feature_bands = descriptions = None
    if bands is not None:
        feature_bands = [bands.index(f) + 1 if f in bands else None for f in features]
        if DESCRIPTIONS_KEY in metadata:
            descriptions = json.loads(metadata[DESCRIPTIONS_KEY])
    return TrainingTable(
        features=df[features],
        target=y.astype(str),
        extra=kept,
        feature_bands=feature_bands,
        raster_descriptions=descriptions,
        crs=crs,
    )


def drop_small_classes(
    table: TrainingTable, min_samples: int
) -> tuple[TrainingTable, list[str]]:
    """Removes classes with fewer than min_samples rows. Also returns their names"""
    counts = table.target.value_counts()
    removed = sorted(counts[counts < min_samples].index)
    keep = ~table.target.isin(removed)
    if not keep.any():
        raise ValueError(f"No class has {min_samples} or more samples")
    extra = None if table.extra is None else table.extra.loc[keep]
    return (
        replace(
            table,
            features=table.features.loc[keep],
            target=table.target.loc[keep],
            extra=extra,
        ),
        removed,
    )
