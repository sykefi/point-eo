"""Argument parsing and exit codes of the installed command"""

import subprocess
import sys

import pytest

from point_eo import __version__, cli


def point_eo(*args):
    return subprocess.run(
        [sys.executable, "-m", "point_eo.cli", *args], capture_output=True, text=True
    )


def test_help_lists_commands():
    result = point_eo("--help")

    assert result.returncode == 0
    assert "sample_raster" in result.stdout


def test_missing_required_argument_fails():
    result = point_eo("predict")

    assert result.returncode == 2
    assert "--model" in result.stderr


def test_missing_command_fails():
    result = point_eo()

    assert result.returncode == 2
    assert "command" in result.stderr


def test_version():
    result = point_eo("--version")

    assert result.returncode == 0
    assert result.stdout == f"point-eo {__version__}\n"


@pytest.mark.parametrize("command", cli.COMMANDS)
def test_command_help(command, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main([command, "--help"])

    assert exit_info.value.code == 0
    assert command in capsys.readouterr().out


def test_parsing_does_not_import_heavy_libraries():
    code = (
        "import sys; from point_eo import cli; cli.build_parser(); "
        "heavy = {'numpy', 'pandas', 'sklearn', 'matplotlib', 'rasterio', "
        "'geopandas'}; print(sorted(heavy & set(sys.modules)))"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "[]"


@pytest.mark.parametrize(
    "command, old, new",
    [
        ("sample_raster", "--input", "--points"),
        ("feature_selection", "--n_features", "--n_features_to_select"),
    ],
)
def test_old_spellings_are_renamed(command, old, new, capsys):
    argv = cli.rename_deprecated([command, old, "5", f"{old}=6"])

    assert argv == [command, new, "5", f"{new}=6"]
    assert f"{old} is deprecated" in capsys.readouterr().err


def test_input_of_other_commands_is_not_renamed():
    argv = ["analysis", "--input", "table.csv"]

    assert cli.rename_deprecated(argv) == argv


def test_abbreviations_are_rejected(capsys):
    with pytest.raises(SystemExit):
        cli.main(
            ["analysis", "--input", "table.csv", "--out_prefix", "run", "--n_est", "5"]
        )

    assert "--n_est" in capsys.readouterr().err


def test_choices_match_the_library():
    from point_eo import nodata, sampling
    from point_eo.cli import common, sample_raster

    assert common.NODATA_POLICIES == nodata.POLICIES
    assert sample_raster.DUPLICATES == sampling.DUPLICATES
