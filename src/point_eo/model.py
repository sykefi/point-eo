"""The model bundle: a classifier with what is needed to use it correctly"""

import hashlib
import logging
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import sklearn

logger = logging.getLogger(__name__)

# Bump when a bundle written by an older version cannot be used any more
FORMAT = 2

# Versions that matter when a pickle is loaded
CHECKED_VERSIONS = ("scikit-learn", "numpy")


def current_versions() -> dict[str, str]:
    from point_eo import __version__

    return {
        "point-eo": __version__,
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
    }


def default_band_numbers(names: list[str]) -> list[int] | None:
    """The band numbers (from 1) of features that all have default names (band0 is
    band 1), or None if some have another name"""
    matches = [re.fullmatch(r"band(\d+)", n) for n in names]
    if not all(matches):
        return None
    return [int(m[1]) + 1 for m in matches if m]


def bands_by_description(names: list[str], descriptions) -> list[int] | None:
    """The band numbers (from 1) of the features by the band descriptions of a
    raster, or None unless every name is the description of exactly one band"""
    descriptions = list(descriptions or [])
    if not all(descriptions.count(n) == 1 for n in names):
        return None
    return [descriptions.index(n) + 1 for n in names]


@dataclass
class ModelBundle:
    """A fitted classifier and what `predict` needs to check its input.

    Attributes:
        estimator: fitted classifier with `predict_proba`
        classes: class labels, in the order of the probabilities
        feature_names: the features in the order of the raster bands, None if
            unknown (a model that was not trained by `analysis`)
        class_table: `{name: (code, colour or None, label or None)}` for the class
            raster, None to number the classes from 1
        versions: of point-eo, scikit-learn and numpy when the model was made
        metadata: free information about the training: table, options, scores
        feature_bands: the raster band number (from 1) of each feature, None for a
            feature that is not a raster band (then the model cannot predict
            rasters). None if the bands are not known
    """

    estimator: Any  # fitted classifier with predict_proba
    classes: list[str]
    feature_names: list[str] | None = None
    class_table: dict[str, tuple] | None = None
    versions: dict[str, str] = field(default_factory=current_versions)
    metadata: dict = field(default_factory=dict)
    format: int = FORMAT
    feature_bands: list[int | None] | None = None

    def __post_init__(self):
        if not hasattr(self.estimator, "predict_proba"):
            raise ValueError(
                f"The model {type(self.estimator).__name__} has no predict_proba"
            )
        self.classes = [str(c) for c in self.classes]
        if len(set(self.classes)) != len(self.classes):
            raise ValueError(f"Class names are not unique: {self.classes}")
        estimator_classes = getattr(self.estimator, "classes_", None)
        if (
            estimator_classes is not None
            and [str(c) for c in estimator_classes] != self.classes
        ):
            raise ValueError(
                f"The classes {self.classes} differ from those of the estimator, "
                f"{[str(c) for c in estimator_classes]}"
            )
        n_features = getattr(self.estimator, "n_features_in_", None)
        if self.feature_names is not None:
            self.feature_names = [str(n) for n in self.feature_names]
            if n_features is not None and n_features != len(self.feature_names):
                raise ValueError(
                    f"The model has {n_features} features, but "
                    f"{len(self.feature_names)} feature names were given"
                )
        if self.feature_bands is not None:
            if self.feature_names is None or len(self.feature_bands) != len(
                self.feature_names
            ):
                raise ValueError("feature_bands needs one value for each feature name")
            numbers = [b for b in self.feature_bands if b is not None]
            if len(set(numbers)) != len(numbers) or any(b < 1 for b in numbers):
                raise ValueError(
                    f"feature_bands must be different band numbers from 1: "
                    f"{self.feature_bands}"
                )
        if self.class_table is not None:
            missing = [c for c in self.classes if c not in self.class_table]
            if missing:
                raise ValueError(f"Classes missing from the class table: {missing}")

    @classmethod
    def from_estimator(cls, estimator, **kwargs) -> "ModelBundle":
        """Wraps a fitted classifier, taking the classes from `classes_`"""
        if not hasattr(estimator, "classes_"):
            raise ValueError("The classifier is not fitted: it has no classes_")
        return cls(
            estimator=estimator,
            classes=[str(c) for c in estimator.classes_],
            **kwargs,
        )

    @property
    def n_features(self) -> int | None:
        if self.feature_names is not None:
            return len(self.feature_names)
        return getattr(self.estimator, "n_features_in_", None)

    def check_bands(self, n_bands: int, descriptions=None) -> list[int]:
        """The bands of a raster that the model reads: numbers from 1, in the order
        of the features. Raises if the raster does not have them.

        `descriptions` are the band descriptions of the raster, None for bands
        without one. The bands are `feature_bands` if the model has them.
        Otherwise they are found by matching the feature names to the
        descriptions, or from default names (band0 is band 1), and as a last
        resort the raster must have as many bands as there are features, in their
        order. A model without feature names reads all bands.
        """
        names = self.feature_names
        described = descriptions is not None and any(d for d in descriptions)
        if names is None:
            self._check_count(n_bands)
            return list(range(1, n_bands + 1))

        by_description = bands_by_description(names, descriptions)
        if self.feature_bands is not None:
            others = [
                n for n, b in zip(names, self.feature_bands, strict=True) if b is None
            ]
            if others:
                raise ValueError(
                    f"The model cannot predict rasters: its features "
                    f"{', '.join(others)} are not bands of the sampled raster"
                )
            bands = [b for b in self.feature_bands if b is not None]
            self._check_highest(bands, n_bands)
            if described and default_band_numbers(names) is None:
                self._warn_descriptions(bands, descriptions, by_description)
        elif by_description is not None:
            bands = by_description
        elif (numbers := default_band_numbers(names)) is not None:
            bands = numbers
            self._check_highest(bands, n_bands)
        else:
            self._check_count(n_bands)
            bands = list(range(1, n_bands + 1))
            if described:
                self._warn_descriptions(bands, descriptions)
            else:
                logger.warning(
                    "The raster does not name its bands, so the features are taken "
                    "from bands 1 to %d in order",
                    n_bands,
                )
        if bands != list(range(1, n_bands + 1)):
            logger.info(
                "The model reads the bands %s of the raster",
                ", ".join(map(str, bands)),
            )
        return bands

    def _check_count(self, n_bands: int) -> None:
        if self.n_features is not None and self.n_features != n_bands:
            raise ValueError(
                f"The model expects {self.n_features} bands, but the raster has "
                f"{n_bands}"
            )

    def _check_highest(self, bands: list[int], n_bands: int) -> None:
        if max(bands) > n_bands:
            raise ValueError(
                f"The model reads band {max(bands)} of the raster, which has only "
                f"{n_bands} bands"
            )

    def _warn_descriptions(self, bands, descriptions, by_description=None) -> None:
        """Warns if the bands are not described by the names of their features"""
        different = [
            f"band {i}: {descriptions[i - 1]!r} in the raster, {n!r} in the model"
            for i, n in zip(bands, self.feature_names or [], strict=True)
            if descriptions[i - 1] != n
        ]
        if not different:
            return
        logger.warning(
            "The band descriptions of the raster differ from the features of the "
            "model, check the band order:\n  %s",
            "\n  ".join(different[:5]) + ("\n  ..." if len(different) > 5 else ""),
        )
        if by_description is not None:
            logger.warning(
                "The raster has bands with these names at other positions (%s). The "
                "model reads the band numbers it was trained with, which is wrong "
                "if the band order of this raster differs",
                ", ".join(map(str, by_description)),
            )

    def check_versions(self) -> None:
        """Warns if the libraries differ from those that made the model"""
        now = current_versions()
        for name in CHECKED_VERSIONS:
            before = self.versions.get(name)
            if before is not None and before != now[name]:
                logger.warning(
                    "The model was made with %s %s, but %s is installed. "
                    "Predictions may differ or fail",
                    name,
                    before,
                    now[name],
                )

    def save(self, path: str | Path) -> Path:
        """Pickles the bundle. A pickle runs code when loaded, so only load
        models you trust."""
        path = Path(path)
        path.write_bytes(pickle.dumps(self))
        return path


def as_bundle(model) -> ModelBundle:
    """The bundle itself, or a bare fitted classifier wrapped into one"""
    if isinstance(model, ModelBundle):
        return model
    return ModelBundle.from_estimator(model)


def load_model(model) -> tuple[ModelBundle, str]:
    """The bundle and a hash that identifies it.

    `model` is a path to a pickle, a bundle or a fitted classifier. A pickle
    of a bare classifier is wrapped.
    """
    if isinstance(model, (str, Path)):
        path = Path(model)
        content = path.read_bytes()
        try:
            loaded = pickle.loads(content)
        except Exception as error:
            raise ValueError(
                f"Cannot load {path}: {error!r}. A model made with another "
                f"version of point-eo or scikit-learn may need to be trained again"
            ) from error
        bundle = as_bundle(loaded)
        if bundle.format > FORMAT:
            raise ValueError(
                f"{path} is in format {bundle.format}, this point-eo reads up to "
                f"{FORMAT}. Upgrade point-eo"
            )
        bundle.check_versions()
        return bundle, hashlib.sha256(content).hexdigest()
    bundle = as_bundle(model)
    return bundle, hashlib.sha256(pickle.dumps(bundle)).hexdigest()


def model_name(path: str | Path) -> str:
    """Names a model file in output names. model.pkl is named after its folder"""
    path = Path(path).resolve()
    if path.stem == "model" and path.parent.name:
        return path.parent.name
    return path.stem
