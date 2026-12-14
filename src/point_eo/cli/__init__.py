"""The `point-eo` command.

Every command module in `point_eo.cli` has `add_args(subparsers)`, which registers
the command and sets its `func`. The modules import only the standard library
at the top, so that parsing arguments does not load the heavy libraries.
"""

import argparse
import sys

from point_eo import __version__
from point_eo.cli import (
    analysis,
    feature_selection,
    postprocess_prediction,
    predict,
    sample_raster,
    set_band_description,
)

COMMANDS = {
    "sample_raster": sample_raster,
    "analysis": analysis,
    "feature_selection": feature_selection,
    "predict": predict,
    "set_band_description": set_band_description,
    "postprocess_prediction": postprocess_prediction,
}


class StrictParser(argparse.ArgumentParser):
    """An argument parser that does not accept abbreviated options"""

    def __init__(self, **kwargs):
        super().__init__(allow_abbrev=False, **kwargs)


def build_parser():
    parser = StrictParser(prog="point-eo")
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(
        title="Available commands",
        dest="command",
        required=True,
        parser_class=StrictParser,
    )
    for module in COMMANDS.values():
        module.add_args(subparsers)
    return parser


def rename_deprecated(argv):
    """Replaces the old spellings of arguments, with a warning.

    The old names are listed in `ALIASES` of the command module and are removed
    after 0.2.x.
    """
    aliases = getattr(COMMANDS.get(argv[0] if argv else None), "ALIASES", {})
    renamed = []
    for arg in argv:
        flag, equals, value = arg.partition("=")
        if flag in aliases:
            print(
                f"Warning: {flag} is deprecated, use {aliases[flag]}", file=sys.stderr
            )
            arg = aliases[flag] + equals + value
        renamed.append(arg)
    return renamed


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    args = build_parser().parse_args(rename_deprecated(argv))
    args.func(args)


if __name__ == "__main__":
    main()
