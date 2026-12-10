"""
Samples the bands of a raster at points
"""

from pathlib import Path
from pprint import pprint

from point_eo.cli.common import add_nodata_args, log_handlers

# The same as `point_eo.sampling.DUPLICATES`, which imports numpy (test_cli checks)
DUPLICATES = ("error", "first", "drop_conflicts", "keep")

ALIASES = {"--input": "--points"}


def add_args(subparser):
    parser = subparser.add_parser(
        "sample_raster",
        help="Sample a raster at points into a training table",
        description="Samples all bands of a raster at points. Writes a training "
        "table (CSV) and the same rows with their geometry.",
    )
    parser.set_defaults(func=main)
    parser.add_argument(
        "--points", required=True, help="Geometry file with the points and the target"
    )
    parser.add_argument("--input_raster", required=True, help="Raster to sample")
    parser.add_argument(
        "--target", required=True, help="Column of the points with the class"
    )
    parser.add_argument("--rename_target", help="target column is renamed to this")
    parser.add_argument("--band_names", help="file with band names as rows")
    add_nodata_args(parser)
    parser.add_argument(
        "--duplicates",
        choices=DUPLICATES,
        default="error",
        help="Points in the same pixel with the same target are reduced to the "
        "first of them. If their targets differ: error stops with a list of "
        "them (default), first keeps the first point, drop_conflicts drops all "
        "of them. keep skips the check and keeps every point",
    )
    parser.add_argument(
        "--mask",
        help="One band raster on the grid of --input_raster. Points where it is 0 "
        "(or nodata) are dropped. Use the same mask in predict",
    )
    parser.add_argument(
        "--coords",
        action="store_true",
        help="Add the columns x and y (coordinates in the CRS of the raster) to "
        "the CSV, for analysis --cv spatial_blocks. They are not features",
    )
    parser.add_argument(
        "--out_prefix", default="", help="Start of the names of the outputs"
    )
    parser.add_argument(
        "--out_folder",
        default=".",
        help="Output folder. Default: the current folder",
    )
    parser.add_argument(
        "--shp",
        action="store_true",
        help="Write the geometries as a Shapefile instead of GeoJSON",
    )


def main(args):
    from point_eo.sampling import read_band_names, sample_raster

    print(f"Sampling raster {args.input_raster} using points from {args.points}")
    band_names = read_band_names(args.band_names) if args.band_names else None
    if band_names:
        print("Using bandnames:")
        pprint(band_names)
    with log_handlers():
        sampled = sample_raster(
            args.points,
            args.input_raster,
            target=args.target,
            rename_target=args.rename_target,
            band_names=band_names,
            nodata=args.nodata,
            dropna=args.dropna,
            duplicates=args.duplicates,
            coords=args.coords,
            mask=args.mask,
        )
    if sampled.target != args.target:
        print(f"Renamed the target column to {sampled.target}")
    print(
        f"Kept {len(sampled.points)} points, dropped {sampled.dropped} "
        f"({sampled.duplicates} of them in a pixel shared with another point"
        + (f", {sampled.outside_mask} outside the mask" if args.mask else "")
        + ")"
    )

    shp_stem = Path(args.points).stem
    raster_stem = Path(args.input_raster).stem

    out_folder = Path(args.out_folder)
    out_folder.mkdir(parents=True, exist_ok=True)
    out_stem = f"{raster_stem}__{shp_stem}__{args.target}"
    if args.out_prefix != "":
        out_stem = f"{args.out_prefix}__{out_stem}"

    suffix = ".shp" if args.shp else ".geojson"

    sampled.points.to_file(out_folder / f"{out_stem}{suffix}")
    sampled.table.to_csv(out_folder / f"{out_stem}.csv", index=False)
    print(f"Saved outputs to {out_folder / f'{out_stem}.csv'}")
