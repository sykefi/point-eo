"""
Classifies a raster: probabilities, classes and confidence
"""

import argparse

from point_eo.cli.common import FORMAT_NOTE, add_nodata_args, log_handlers


def output_list(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def band_list(value):
    try:
        numbers = [int(item) for item in value.split(",")]
    except ValueError:
        numbers = []
    if not numbers or min(numbers) < 1:
        raise argparse.ArgumentTypeError(
            f"must be band numbers from 1 like 8,7,3, not {value}"
        )
    return numbers


def add_args(subparser):
    parser = subparser.add_parser(
        "predict",
        help="Classify a raster with a trained model",
        description="Classifies a raster tile by tile and writes Cloud Optimized "
        "GeoTIFFs of probabilities, classes and confidence.",
    )
    parser.set_defaults(func=main)
    parser.add_argument("--model", required=True, help="Location of the pickled model")
    parser.add_argument(
        "--input_raster", required=True, help="The input raster to be classified"
    )
    parser.add_argument("--out_folder", required=True, help="Output folder")
    parser.add_argument(
        "--bands",
        type=band_list,
        help="Raster bands to read, as numbers from 1 in the order of the features "
        "of the model, such as 8,7,3. Default: the bands the model was trained "
        "on, found by their names if the raster has them elsewhere",
    )
    parser.add_argument(
        "--outputs",
        type=output_list,
        help="Comma separated list of the rasters to write: proba (one band per "
        "class), class and confidence. Default all three",
    )
    parser.add_argument(
        "--class_table",
        help="CSV with the columns code,name[,label][,color] that sets the "
        "values, names and colours of the class raster. Default: the table stored "
        "in the model, else classes numbered from 1",
    )
    parser.add_argument(
        "--extent",
        help="Geometry file. Only pixels inside it are classified and the output "
        "is cropped to its bounds",
    )
    parser.add_argument(
        "--mask",
        help="One band raster on the grid of --input_raster. Only pixels where it "
        "is not 0 are classified, and a tile with none is not read. Use the mask "
        "that selected the training points. Combines with --extent",
    )
    parser.add_argument(
        "--tile_size",
        type=int,
        help="Side of the processing tiles in pixels. Default: chosen from "
        "--workers and --memory_mb",
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="Tiles classified at the same time. Default: the number of CPUs",
    )
    parser.add_argument(
        "--memory_mb",
        type=int,
        default=4096,
        help="Approximate memory for the tiles being classified, not counting the "
        "model and the GDAL cache. Limits --workers. Default 4096",
    )
    parser.add_argument(
        "--bit_depth",
        type=int,
        choices=[8, 16],
        default=8,
        help="Bits of the probability and confidence rasters. Default 8",
    )
    add_nodata_args(parser)
    parser.add_argument(
        "--assign_crs", help="CRS of the outputs, only for rasters without one"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace earlier outputs and discard the tiles of an unfinished run",
    )
    parser.add_argument(
        "--keep_tiles",
        action="store_true",
        help="Keep the tiles after joining them into the outputs",
    )
    parser.add_argument(
        "--verbose", type=int, default=1, help="0 shows only warnings. Default 1"
    )


def main(args):
    from point_eo.inference import OUTPUTS, predict_raster

    if args.verbose:
        print(FORMAT_NOTE)
    with log_handlers(args.verbose):
        result = predict_raster(
            args.model,
            args.input_raster,
            args.out_folder,
            extent=args.extent,
            mask=args.mask,
            outputs=OUTPUTS if args.outputs is None else args.outputs,
            class_table=args.class_table,
            bands=args.bands,
            tile_size=args.tile_size,
            workers=args.workers,
            memory_mb=args.memory_mb,
            bit_depth=args.bit_depth,
            nodata=args.nodata,
            dropna=args.dropna,
            assign_crs=args.assign_crs,
            overwrite=args.overwrite,
            keep_tiles=args.keep_tiles,
            progress=args.verbose > 0,
        )
    if args.verbose:
        for path in result.outputs.values():
            print(f"Wrote {path}")
