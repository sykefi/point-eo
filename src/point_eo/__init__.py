"""Training classifiers on point-sampled Earth observation data and running them
over large rasters.

The names in `__all__` are the public API. They are imported on first use, so
that `import point_eo` (and the command line parser) does not load numpy,
rasterio, scikit-learn and the other heavy libraries.
"""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("point-eo")
except PackageNotFoundError:  # run from a source tree that is not installed
    __version__ = "unknown"

# name -> module that defines it
_PUBLIC = {
    "ModelBundle": "point_eo.model",
    "load_model": "point_eo.model",
    "read_table": "point_eo.tables",
    "TrainingTable": "point_eo.tables",
    "sample_raster": "point_eo.sampling",
    "SampledPoints": "point_eo.sampling",
    "build_random_forest": "point_eo.training",
    "cross_validate": "point_eo.training",
    "select_features": "point_eo.selection",
    "predict_array": "point_eo.inference",
    "predict_raster": "point_eo.inference",
    "predict_points": "point_eo.inference",
    "evaluate_predictions": "point_eo.evaluation",
    "ranking_scores": "point_eo.evaluation",
    "group_bootstrap": "point_eo.evaluation",
    "valid_mask": "point_eo.inference",
    "postprocess_raster": "point_eo.postprocess",
    "set_band_descriptions": "point_eo.postprocess",
}

__all__ = ["__version__", *_PUBLIC]


def __getattr__(name: str):
    if name in _PUBLIC:
        value = getattr(import_module(_PUBLIC[name]), name)
        globals()[name] = value  # found directly next time
        return value
    raise AttributeError(f"module 'point_eo' has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *_PUBLIC])
