"""
Names the bands of a raster after the classes in a label map
"""


def add_args(subparser):
    parser = subparser.add_parser(
        "set_band_description",
        help="Name the bands of a raster after the classes",
        description="Names the bands of a raster after the classes in a label map.",
    )
    parser.set_defaults(func=main)
    parser.add_argument("--input_raster", required=True, help="path to geotiff")
    parser.add_argument(
        "--label_map", required=True, help="path to file with class names"
    )


def main(args):
    import rasterio as rio

    from point_eo.postprocess import read_label_map, set_band_descriptions

    with rio.open(args.input_raster) as ds:
        count = ds.count
    set_band_descriptions(args.input_raster, read_label_map(args.label_map, count))
    print("Done!")
