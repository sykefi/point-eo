"""Selecting features"""

import logging

import numpy as np
from sklearn.base import clone
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.model_selection import StratifiedGroupKFold

logger = logging.getLogger(__name__)


def select_features(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    n_features: int | str = "auto",
    direction: str = "forward",
    groups: np.ndarray | None = None,
    random_state: int | None = None,
) -> list[str]:
    """Names of the features chosen by sequential selection, in column order.

    The estimator itself is not fitted. This fits it many times and is slow
    with many features. With groups (one label per row, for example from
    `spatial_blocks`) all the rows of a group are in the same fold, as in
    `cross_validate`; random_state shuffles these folds.
    """
    cv = 5  # stratified folds in the order of the rows
    if groups is not None:
        splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=random_state
        )
        cv = list(splitter.split(X, y, groups))
    selector = SequentialFeatureSelector(
        clone(estimator),
        direction=direction,
        n_features_to_select=n_features,
        cv=cv,
    )
    selector.fit(X, y)
    return [
        name
        for name, keep in zip(feature_names, selector.get_support(), strict=True)
        if keep
    ]
