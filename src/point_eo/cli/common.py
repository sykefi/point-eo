"""Shared by the commands"""

import argparse
import logging
from contextlib import contextmanager
from pathlib import Path

# Shown during 0.2.x
FORMAT_NOTE = (
    "Note: probability and class rasters differ from those of point-eo 0.1.x, "
    "see changelog.md"
)


# The same as `point_eo.nodata.POLICIES`, which imports numpy (test_cli checks)
NODATA_POLICIES = ("any", "all")


def add_nodata_args(parser):
    """--nodata and --dropna, the same in sample_raster and predict"""
    parser.add_argument(
        "--nodata",
        type=float,
        help="Value that marks nodata, instead of the nodata value of the raster",
    )
    parser.add_argument(
        "--dropna",
        choices=NODATA_POLICIES,
        default="any",
        help="any: a pixel is nodata when any of its bands is (in predict: of the "
        "bands the model reads). all: only when all of them are, and the nodata "
        "values of the other bands are then used as data. Use the same in "
        "sample_raster and predict. Default any",
    )


@contextmanager
def log_handlers(verbose: int = 1, log_file=None):
    """Shows the log messages of the package while a command runs.

    They go to stderr and, if given, to log_file. The handlers are removed
    afterwards, so that several commands can run in one process.
    """
    logger = logging.getLogger("point_eo")
    handlers = [logging.StreamHandler()]
    if log_file is not None:
        handlers.append(logging.FileHandler(log_file, mode="w", encoding="utf-8"))
    level = logger.level
    for handler in handlers:
        logger.addHandler(handler)
    logger.setLevel(logging.INFO if verbose else logging.WARNING)
    try:
        yield
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()
        logger.setLevel(level)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {number}")
    return number


def sample_size(value: str) -> int | float:
    """A number of rows (an integer, 1 or more) or a fraction of them (0 to 1)"""
    try:
        number = int(value) if value.strip().isdigit() else float(value)
    except ValueError:
        number = 0
    if isinstance(number, int) and number >= 1:
        return number
    if isinstance(number, float) and 0 < number < 1:
        return number
    raise argparse.ArgumentTypeError(
        f"must be a number of rows (1 or more) or a fraction between 0 and 1, "
        f"not {value}"
    )


def name_list(value: str) -> list[str]:
    names = [name.strip() for name in value.split(",") if name.strip()]
    if not names:
        raise argparse.ArgumentTypeError("must be a comma-separated list of names")
    return names


# Side of a block of spatial_blocks for a GeoPackage, in metres
DEFAULT_BLOCK_SIZE = 10_000


def is_geopackage(path: str) -> bool:
    return Path(path).suffix.lower() == ".gpkg"


def add_cv_args(parser):
    """Arguments that choose how cross-validation splits the data"""
    parser.add_argument(
        "--cv",
        choices=["spatial_blocks", "random", "group"],
        default="spatial_blocks",
        help="How the data is split into folds. spatial_blocks: square blocks of "
        "--block_size, each in one fold, from the geometry of a GeoPackage or the "
        "columns --x_column and --y_column of a CSV. group: all rows with the same "
        "value in --group_column in one fold. random: stratified random folds, "
        "which overestimate the accuracy when neighbouring points are alike. "
        "Default spatial_blocks",
    )
    parser.add_argument(
        "--block_size",
        type=float,
        help="Side of a block for --cv spatial_blocks, in the units of the "
        "coordinates (metres for a geographic CRS). Default 10 km for a "
        "GeoPackage, required for a CSV",
    )
    parser.add_argument(
        "--x_column",
        help="Column of a CSV with the x coordinates, for --cv spatial_blocks. "
        "Default x",
    )
    parser.add_argument(
        "--y_column",
        help="Column of a CSV with the y coordinates, for --cv spatial_blocks. "
        "Default y",
    )
    parser.add_argument(
        "--group_column", help="Column with the group of each row, for --cv group"
    )


def split_columns(args) -> list[str]:
    """The columns of the table that args use for the folds, not as features"""
    if args.cv == "spatial_blocks":
        if is_geopackage(args.input):
            if args.x_column or args.y_column:
                raise ValueError(
                    "--x_column and --y_column are for CSV input: the coordinates "
                    "of a GeoPackage come from its geometry"
                )
            return []
        if args.block_size is None:
            raise ValueError(
                "A CSV has no CRS, so --cv spatial_blocks (the default) needs "
                "--block_size in the units of the coordinate columns x and y "
                "(--x_column, --y_column). Or split at random with --cv random"
            )
        return [args.x_column or "x", args.y_column or "y"]
    if args.cv == "group":
        if not args.group_column:
            raise ValueError("--cv group needs --group_column")
        return [args.group_column]
    return []


def block_coordinates(args, table):
    """x, y and the block size for the spatial blocks of table"""
    import numpy as np

    if not is_geopackage(args.input):
        x, y = (table.extra[c].to_numpy() for c in split_columns(args))
        for name, values in (("x", x), ("y", y)):
            if not np.issubdtype(values.dtype, np.number):
                raise ValueError(f"The {name} coordinates are not numbers")
        return x, y, args.block_size, ""

    x, y = table.extra["x"].to_numpy(), table.extra["y"].to_numpy()
    crs = table.crs
    if crs is None:
        if args.block_size is None:
            raise ValueError(
                f"{args.input} has no CRS: give --block_size in the units of its "
                f"coordinates"
            )
        return x, y, args.block_size, ""
    if crs.is_geographic:
        import geopandas as gpd

        points = gpd.GeoSeries(gpd.points_from_xy(x, y), crs=crs)
        points = points.to_crs(points.estimate_utm_crs())
        x, y, crs = points.x.to_numpy(), points.y.to_numpy(), points.crs
        logging.getLogger(__name__).info(
            "The coordinates are geographic: the blocks are made in %s", crs.name
        )
    unit = crs.axis_info[0]
    size = args.block_size or DEFAULT_BLOCK_SIZE / unit.unit_conversion_factor
    return x, y, size, f" {unit.unit_name}"


def cv_groups(args, table):
    """The group of every row of table for the cross-validation, or None.

    Sets args.block_size to the size that is used, so that it is recorded."""
    import numpy as np

    from point_eo.training import spatial_blocks

    logger = logging.getLogger(__name__)
    if args.cv == "random":
        logger.info("Cross-validation with random folds")
        return None
    if table.extra.isna().any().any():
        raise ValueError(
            "Rows without a value in the columns that split the data: "
            f"{', '.join(table.extra.columns[table.extra.isna().any()])}"
        )
    if args.cv == "group":
        logger.info("Cross-validation by group")
        return table.extra[args.group_column].to_numpy()
    x, y, args.block_size, unit = block_coordinates(args, table)
    groups = spatial_blocks(x, y, args.block_size)
    logger.info(
        "Cross-validation by spatial blocks of %g%s: %d blocks with points",
        args.block_size,
        unit,
        len(np.unique(groups)),
    )
    return groups


def add_table_args(parser):
    """Arguments of the commands that read a training table"""
    parser.add_argument(
        "--input",
        required=True,
        help="Training data: a GeoPackage from sample_raster, or a CSV, which "
        "needs --target and --features",
    )
    parser.add_argument(
        "--target",
        help="Column with the class. Default: the target of sample_raster, stored "
        "in the GeoPackage",
    )
    features = parser.add_mutually_exclusive_group()
    features.add_argument(
        "--features",
        type=name_list,
        help='Comma-separated feature columns, or patterns such as "B*" (in '
        "double quotes), which match in the order of the table. Default: the bands "
        "of sample_raster, stored in the GeoPackage",
    )
    features.add_argument(
        "--features_file",
        help="File with one feature column (or pattern) per line, instead of "
        "--features",
    )
    parser.add_argument(
        "--out_folder",
        default="model_fitting",
        help="Output folder. Default model_fitting",
    )
    parser.add_argument(
        "--out_prefix", required=True, help="Start of the names of the outputs"
    )
    parser.add_argument(
        "--separator", default=",", help="Column separator of a CSV. Default ','"
    )
    parser.add_argument(
        "--decimal", default=".", help="Decimal character of a CSV. Default '.'"
    )
    parser.add_argument(
        "--remove_classes_smaller_than",
        type=int,
        help="Classes with fewer samples than this are removed. Default: none",
    )
    parser.add_argument(
        "--random_seed", type=int, help="Set a value for reproducible results"
    )


def read_features_file(path: str) -> list[str]:
    """The names in a file with one per line, blank lines skipped"""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    names = [line.strip() for line in lines if line.strip()]
    if not names:
        raise ValueError(f"{path} lists no features")
    return names


def load_table(args):
    """The training table of args, with its columns and classes logged"""
    from point_eo import tables

    logger = logging.getLogger(__name__)
    features = args.features
    if args.features_file:
        features = read_features_file(args.features_file)
    extra = split_columns(args)
    table = tables.read_table(
        args.input,
        target=args.target,
        features=features,
        extra=extra,
        coordinates=args.cv == "spatial_blocks" and is_geopackage(args.input),
        separator=args.separator,
        decimal=args.decimal,
    )
    logger.info("Input: %s", args.input)
    logger.info("Target column: %s", table.target.name)
    if args.cv != "spatial_blocks" and {"x", "y"} <= set(table.feature_names):
        logger.warning(
            "The columns x and y are used as features. If they are coordinates, "
            "leave them out of --features"
        )
    logger.info("Feature columns:")
    for i, name in enumerate(table.feature_names, start=1):
        logger.info("  %d\t%s", i, name)
    logger.info("Rows: %d", len(table.target))

    removed = []
    if args.remove_classes_smaller_than:
        table, removed = tables.drop_small_classes(
            table, args.remove_classes_smaller_than
        )
        if removed:
            logger.info(
                "Removed classes with fewer than %d samples: %s",
                args.remove_classes_smaller_than,
                ", ".join(removed),
            )
    logger.info("\nSamples per class:\n%s\n", table.target.value_counts().to_string())
    return table, removed
