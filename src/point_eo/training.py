"""Building, cross-validating and fitting classifiers"""

import logging
from dataclasses import dataclass

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
)

from point_eo.evaluation import scores
from point_eo.importance import permutation_scores

logger = logging.getLogger(__name__)


@dataclass
class Fold:
    y_true: np.ndarray
    y_pred: np.ndarray
    importances: np.ndarray | None = None  # (features, repeats)
    test_index: np.ndarray | None = None  # rows of the data that were tested
    # (tested rows, classes of the whole data): the probabilities of the fold's
    # model, 0 for a class that its training rows did not have
    proba: np.ndarray | None = None


@dataclass
class CrossValidation:
    classes: list[str]  # of all the data, not only the tested folds
    folds: list[Fold]

    @property
    def y_true(self) -> np.ndarray:
        return np.concatenate([fold.y_true for fold in self.folds])

    @property
    def y_pred(self) -> np.ndarray:
        return np.concatenate([fold.y_pred for fold in self.folds])

    @property
    def proba(self) -> np.ndarray | None:
        """(tested rows, classes) in the order of `y_true`, None if not kept"""
        if any(fold.proba is None for fold in self.folds):
            return None
        return np.concatenate([fold.proba for fold in self.folds])

    @property
    def test_index(self) -> np.ndarray | None:
        """Row of the data of each tested sample, in the order of `y_true`"""
        if any(fold.test_index is None for fold in self.folds):
            return None
        return np.concatenate([fold.test_index for fold in self.folds])

    @property
    def fold_number(self) -> np.ndarray:
        """Number of the fold of each tested sample, in the order of `y_true`"""
        return np.concatenate(
            [np.full(len(fold.y_true), i) for i, fold in enumerate(self.folds)]
        )


def build_random_forest(
    *,
    n_estimators: int = 100,
    criterion: str = "gini",
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    max_samples: int | float | None = None,
    random_state: int | None = None,
) -> RandomForestClassifier:
    """A random forest using all the cores. min_samples_leaf and max_samples
    (rows per tree: a count, or a fraction of the rows) make the trees smaller,
    which saves memory and the size of the saved model"""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        criterion=criterion,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_samples=max_samples,
        random_state=random_state,
        n_jobs=-1,
    )


def spatial_blocks(x: np.ndarray, y: np.ndarray, block_size: float) -> np.ndarray:
    """Numbers the square blocks of block_size (in the units of x and y) that
    contain the points, so that they can be used as groups"""
    if not block_size > 0:
        raise ValueError(f"block_size must be positive, not {block_size}")
    cells = np.column_stack([np.floor(x / block_size), np.floor(y / block_size)])
    return np.unique(cells, axis=0, return_inverse=True)[1].ravel()


def cross_validate(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_splits: int = 5,
    random_state: int | None = None,
    importance_repeats: int = 0,
    groups: np.ndarray | None = None,
) -> CrossValidation:
    """Stratified cross-validation, keeping the predictions of every fold.

    With groups (one label per row, for example from `spatial_blocks`) all the
    rows of a group are in the same fold, and the classes are balanced as well
    as that allows. This is for data where neighbouring rows are alike.
    With n_splits=1 there is one split with 20 % of the data for testing.
    With importance_repeats the permutation importance of each test fold is
    computed too. The estimator itself is not fitted.
    """
    classes, counts = np.unique(y, return_counts=True)
    if groups is not None and len(np.unique(groups)) < max(n_splits, 2):
        raise ValueError(
            f"Only {len(np.unique(groups))} groups for {n_splits} folds. "
            "Use smaller blocks or fewer folds"
        )
    if n_splits == 1:
        if groups is None:
            splitter = StratifiedShuffleSplit(
                n_splits=1, test_size=0.2, random_state=random_state
            )
        else:
            splitter = GroupShuffleSplit(
                n_splits=1, test_size=0.2, random_state=random_state
            )
    else:
        if groups is None:
            splitter = StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=random_state
            )
        else:
            splitter = StratifiedGroupKFold(
                n_splits=n_splits, shuffle=True, random_state=random_state
            )
        for name, count in zip(classes, counts, strict=True):
            if count < n_splits:
                logger.warning(
                    "Class %s has %d samples, fewer than the %d folds",
                    name,
                    count,
                    n_splits,
                )
            elif groups is not None:
                in_groups = len(np.unique(groups[y == name]))
                if in_groups < n_splits:
                    logger.warning(
                        "Class %s is in %d groups (spatial blocks), fewer than the "
                        "%d folds: it cannot be in every test fold",
                        name,
                        in_groups,
                        n_splits,
                    )

    folds = []
    for i, (train, test) in enumerate(splitter.split(X, y, groups)):
        model = clone(estimator).fit(X[train], y[train])
        proba = np.zeros((len(test), len(classes)))
        # a class that is missing from the training rows has no column in the model
        proba[:, np.searchsorted(classes, model.classes_)] = model.predict_proba(
            X[test]
        )
        fold = Fold(
            y_true=y[test],
            y_pred=classes[proba.argmax(axis=1)],
            test_index=test,
            proba=proba,
        )
        result = scores(fold.y_true, fold.y_pred)
        logger.info(
            "Fold %d: accuracy %.3f, weighted F1 %.3f",
            i,
            result["accuracy"],
            result["f1_weighted"],
        )
        if importance_repeats:
            fold.importances = permutation_scores(
                model,
                X[test],
                y[test],
                n_repeats=importance_repeats,
            )
        folds.append(fold)
        del model  # a forest can be large: free it before the next fold
    return CrossValidation(classes=[str(c) for c in classes], folds=folds)
