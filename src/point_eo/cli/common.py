"""Shared by the commands"""

import argparse
import logging
from contextlib import contextmanager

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
        help="any: a pixel is nodata when any of its bands is. all: only when all "
        "its bands are, and the nodata values of the other bands are then used as "
        "data. Use the same in sample_raster and predict. Default any",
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


def add_cv_args(parser):
    """Arguments that choose how cross-validation splits the data"""
    parser.add_argument(
        "--cv",
        choices=["random", "spatial_blocks", "group"],
        default="random",
        help="How the data is split into folds. random: stratified random "
        "folds. spatial_blocks: square blocks of --block_size, each in one "
        "fold, from the columns --x_column and --y_column. group: all rows "
        "with the same value in --group_column in one fold. Use the last two "
        "when neighbouring points are alike, as random folds then overestimate "
        "the accuracy. Default random",
    )
    parser.add_argument(
        "--block_size",
        type=float,
        help="Side of a block in the units of the coordinates, for --cv spatial_blocks",
    )
    parser.add_argument(
        "--x_column",
        default="x",
        help="Column with the x coordinates, for --cv spatial_blocks. "
        "sample_raster --coords writes x and y. Default x",
    )
    parser.add_argument(
        "--y_column",
        default="y",
        help="Column with the y coordinates, for --cv spatial_blocks. Default y",
    )
    parser.add_argument(
        "--group_column", help="Column with the group of each row, for --cv group"
    )


def split_columns(args) -> list[str]:
    """The columns of the table that args use for the folds, not as features"""
    if args.cv == "spatial_blocks":
        if args.block_size is None:
            raise ValueError("--cv spatial_blocks needs --block_size")
        return [args.x_column, args.y_column]
    if args.cv == "group":
        if not args.group_column:
            raise ValueError("--cv group needs --group_column")
        return [args.group_column]
    return []


def cv_groups(args, table):
    """The group of every row of table for the cross-validation, or None"""
    import numpy as np

    from point_eo.training import spatial_blocks

    if args.cv == "random":
        return None
    logging.getLogger(__name__).info(
        "Cross-validation by %s", args.cv.replace("_", " ")
    )
    if args.cv == "group":
        return table.extra[args.group_column].to_numpy()
    x, y = (table.extra[c].to_numpy() for c in (args.x_column, args.y_column))
    for name, values in (("x", x), ("y", y)):
        if not np.issubdtype(values.dtype, np.number):
            raise ValueError(f"The {name} coordinates are not numbers")
    return spatial_blocks(x, y, args.block_size)


def add_table_args(parser):
    """Arguments of the commands that read a training table"""
    parser.add_argument(
        "--input",
        required=True,
        help="CSV with the training data. Unless --target and --features say "
        "otherwise, the first column is the target and the others are features "
        "in the band order of the raster",
    )
    parser.add_argument(
        "--target",
        help="Column with the class. Default: the first column",
    )
    parser.add_argument(
        "--features",
        type=name_list,
        help="Comma-separated feature columns, in the band order of the raster. "
        "Default: all columns except the target and those used by --cv",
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
        "--separator", default=",", help="Column separator of the CSV. Default ','"
    )
    parser.add_argument(
        "--decimal", default=".", help="Decimal character of the CSV. Default '.'"
    )
    parser.add_argument(
        "--remove_classes_smaller_than",
        type=int,
        help="Classes with fewer samples than this are removed. Default: none",
    )
    parser.add_argument(
        "--random_seed", type=int, help="Set a value for reproducible results"
    )


def load_table(args):
    """The training table of args, with its columns and classes logged"""
    from point_eo import tables

    logger = logging.getLogger(__name__)
    table = tables.read_table(
        args.input,
        target=args.target,
        features=args.features,
        extra=split_columns(args),
        separator=args.separator,
        decimal=args.decimal,
    )
    logger.info("Input: %s", args.input)
    logger.info("Target column: %s", table.target.name)
    if args.cv == "random" and {"x", "y"} <= set(table.feature_names):
        logger.warning(
            "The columns x and y are used as features. If they are coordinates, "
            "use --cv spatial_blocks or list the features with --features"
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
