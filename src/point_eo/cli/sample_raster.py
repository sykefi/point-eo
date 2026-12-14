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
        description="Samples all bands of a raster at points. Writes a GeoPackage "
        "in the CRS of the raster with the attributes of the points and a column "
        "for every band, which analysis reads.",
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
    parser.add_argument(
        "--band_names",
        help="File with band names as rows. Default: the band descriptions of the "
        "raster, or band0, band1, ...",
    )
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
        "--out_prefix", default="", help="Start of the names of the outputs"
    )
    parser.add_argument(
        "--out_folder",
        default=".",
        help="Output folder. Default: the current folder",
    )
    parser.add_argument(
        "--minimal",
        action="store_true",
        help="Write only the target and the bands, not the other attributes of the "
        "points",
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Also write a CSV with the same columns and the coordinates x and y",
    )
    parser.add_argument(
        "--shp",
        action="store_true",
        help="Also write a Shapefile, which cuts column names to 10 characters",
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
            mask=args.mask,
            minimal=args.minimal,
            reserved_names=("x", "y") if args.csv else (),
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

    gpkg = sampled.save(out_folder / f"{out_stem}.gpkg")
    print(f"Saved outputs to {gpkg}")
    if args.csv:
        print(f"and {sampled.save_csv(out_folder / f'{out_stem}.csv')}")
    if args.shp:
        shp = out_folder / f"{out_stem}.shp"
        sampled.points.to_file(shp)
        print(f"and {shp}")
