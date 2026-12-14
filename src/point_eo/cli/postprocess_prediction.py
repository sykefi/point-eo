"""
Class and confidence rasters from a probability raster of predict
"""

from point_eo.cli.common import FORMAT_NOTE, log_handlers


def add_args(subparser):
    parser = subparser.add_parser(
        "postprocess_prediction",
        help="Make class and confidence rasters from a probability raster",
        description="Makes the class and confidence rasters again from a "
        "probability raster written by predict.",
    )
    parser.set_defaults(func=main)
    parser.add_argument(
        "--input_raster", required=True, help="Probability raster written by predict"
    )
    parser.add_argument("--out_folder", required=True, help="Output folder")
    parser.add_argument(
        "--label_map",
        help="File with the class names, one per band. Default: the band names",
    )
    parser.add_argument(
        "--class_table",
        help="CSV with the columns code,name[,label][,color] that sets the "
        "values, names and colours of the class raster. Default: classes numbered "
        "from 1",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing outputs"
    )


def main(args):
    import rasterio as rio

    from point_eo.postprocess import postprocess_raster, read_label_map

    print(FORMAT_NOTE)
    labels = None
    if args.label_map:
        with rio.open(args.input_raster) as src:
            labels = read_label_map(args.label_map, src.count)
    with log_handlers():
        outputs = postprocess_raster(
            args.input_raster,
            args.out_folder,
            labels=labels,
            class_table=args.class_table,
            overwrite=args.overwrite,
        )
    for path in outputs.values():
        print(f"Wrote {path}")
