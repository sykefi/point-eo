"""The public API in `point_eo/__init__.py`"""

import subprocess
import sys
from importlib.metadata import version

import pytest

import point_eo


def test_version_comes_from_the_package_metadata():
    assert point_eo.__version__ == version("point-eo")


def test_import_does_not_load_heavy_libraries():
    code = (
        "import sys, point_eo; "
        "heavy = {'numpy', 'pandas', 'sklearn', 'matplotlib', 'rasterio', "
        "'geopandas'}; print(sorted(heavy & set(sys.modules)))"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "[]"


@pytest.mark.parametrize("name", point_eo.__all__)
def test_public_names_resolve(name):
    assert getattr(point_eo, name) is not None
    assert name in dir(point_eo)


def test_public_names_are_the_library_objects():
    from point_eo.inference import predict_raster

    assert point_eo.predict_raster is predict_raster


def test_unknown_name_raises_attribute_error():
    with pytest.raises(AttributeError, match="no_such_name"):
        _ = point_eo.no_such_name
