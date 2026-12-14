"""Classification metrics. Everything returned here can be written as JSON"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    roc_auc_score,
)


def scores(y_true, y_pred) -> dict[str, float]:
    """Scores over the classes that occur in y_true or y_pred"""
    kwargs = dict(zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", **kwargs)
        ),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", **kwargs)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", **kwargs)),
    }


def class_scores(y_true, y_pred, classes: list[str]) -> dict[str, dict]:
    """Precision, recall, F1 and support of every class"""
    values = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )
    return {
        name: {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(support),
        }
        for name, precision, recall, f1, support in zip(classes, *values, strict=True)
    }


def ranking_scores(y_true, proba, classes: list[str]) -> dict[str, dict]:
    """How well the probability of each class ranks its samples above the others.

    One class against the rest, from `proba` (samples, classes) with the columns
    in the order of `classes`. Per class: "prevalence" (the share of the samples,
    what the average precision of a random ranking would be), "average_precision"
    and "roc_auc". The scores are None for a class that has no samples or only
    samples in `y_true`, where they are not defined.

    These need no threshold, so they suit probabilities that are used as a map
    of potential occurrence and not as a class: the argmax class of a rare class
    can have a poor recall while its probability still ranks well.
    """
    y_true = np.asarray(y_true).astype(str)
    proba = np.asarray(proba, dtype=float)
    if proba.shape != (len(y_true), len(classes)):
        raise ValueError(
            f"proba has shape {proba.shape}, expected {(len(y_true), len(classes))}"
        )
    result = {}
    for i, name in enumerate(classes):
        positive = y_true == str(name)
        defined = 0 < positive.sum() < len(positive)
        result[str(name)] = {
            "prevalence": float(positive.mean()),
            "average_precision": float(average_precision_score(positive, proba[:, i]))
            if defined
            else None,
            "roc_auc": float(roc_auc_score(positive, proba[:, i])) if defined else None,
        }
    return result


def with_ranking(per_class: dict, y_true, proba, classes) -> dict:
    """`per_class` with the ranking scores of the classes in `classes` added"""
    ranking = ranking_scores(y_true, proba, classes)
    return {
        name: {**scores, **ranking.get(name, {})} for name, scores in per_class.items()
    }


def evaluate(cv) -> dict:
    """Metrics of a CrossValidation.

    "overall" pools the predictions of all folds, "fold_mean" and "fold_std"
    summarise the scores of the single folds. The confusion matrix has counts,
    with true classes in rows and predicted classes in columns, both in the
    order of "classes". "per_class" also has the ranking scores of
    `ranking_scores` when the folds kept their probabilities.
    """
    folds = [scores(fold.y_true, fold.y_pred) for fold in cv.folds]
    per_class = class_scores(cv.y_true, cv.y_pred, cv.classes)
    if cv.proba is not None:
        per_class = with_ranking(per_class, cv.y_true, cv.proba, cv.classes)
    return {
        "classes": cv.classes,
        "overall": scores(cv.y_true, cv.y_pred),
        "fold_mean": {k: float(np.mean([f[k] for f in folds])) for k in folds[0]},
        "fold_std": {k: float(np.std([f[k] for f in folds])) for k in folds[0]},
        "folds": folds,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            cv.y_true, cv.y_pred, labels=cv.classes
        ).tolist(),
    }


def cv_predictions(cv, extra: pd.DataFrame | None = None) -> pd.DataFrame:
    """The tested samples of a CrossValidation as a table, fold by fold.

    Columns: `y_true`, `y_pred`, `proba_<class>` for every class (when the folds
    kept their probabilities), `fold`, `row` (the row of the training table) and
    the columns of `extra` (coordinates, groups; one row per row of the training
    table) for the same rows. With these, a score can be recomputed or mapped
    for any threshold, region or group.
    """
    table = pd.DataFrame({"y_true": cv.y_true, "y_pred": cv.y_pred})
    if cv.proba is not None:
        proba = pd.DataFrame(
            cv.proba, columns=pd.Index([f"proba_{c}" for c in cv.classes])
        )
        table = pd.concat([table, proba], axis=1)
    table["fold"] = cv.fold_number
    rows = cv.test_index
    if rows is not None:
        table["row"] = rows
        if extra is not None:
            extra = extra.iloc[rows].reset_index(drop=True)
            table = pd.concat([table, extra], axis=1)
    return table


def group_bootstrap(
    groups,
    statistic,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict:
    """Confidence interval of a score, resampling whole groups (for example the
    field sites) instead of samples.

    Samples of one group are alike, so the number of groups, not the number of
    samples, tells how much the score can be trusted. `statistic(index)` gets an
    array of sample positions (the samples of the resampled groups, a group that
    was drawn twice appears twice) and returns a number, or NaN when it is not
    defined (a resample without a positive). NaNs are left out of the interval.

    Returns "estimate" (on all samples), "low" and "high" (percentile interval),
    "n_groups", "n_boot" (the resamples that gave a number) and "confidence".
    """
    groups = np.asarray(groups)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        draws.append(float(statistic(np.concatenate([members[i] for i in pick]))))
    draws = np.array(draws)
    draws = draws[~np.isnan(draws)]
    tail = 100 * (1 - confidence) / 2
    low, high = (
        np.percentile(draws, [tail, 100 - tail]) if len(draws) else (np.nan,) * 2
    )
    return {
        "estimate": float(statistic(np.arange(len(groups)))),
        "low": float(low),
        "high": float(high),
        "n_groups": len(members),
        "n_boot": len(draws),
        "confidence": confidence,
    }


def evaluate_predictions(y_true, y_pred, classes=None, proba=None) -> dict:
    """Metrics of predictions on data that the model was not trained on.

    Labels are compared as strings. `classes` fixes the order of the classes in
    the result, usually `model.classes`; labels in `y_true` or `y_pred` that are
    not in it are added at the end, so that nothing is left out of the confusion
    matrix. Without `classes` they are the sorted labels that occur.

    With `proba` (samples, classes), the columns in the order of `classes`, which
    is then required, "per_class" also has the ranking scores of `ranking_scores`
    (`predict_points` gives the columns `proba_<class>`).

    Returns "n", "classes", "overall" (accuracy, precision, F1), "per_class"
    (precision, recall, F1 and support; a class without points in `y_true`
    has support 0) and "confusion_matrix", as in `evaluate`.
    """
    y_true = np.asarray(y_true).astype(str)
    y_pred = np.asarray(y_pred).astype(str)
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true has {len(y_true)} values and y_pred {len(y_pred)}")
    if len(y_true) == 0:
        raise ValueError("No predictions to evaluate")
    classes = [] if classes is None else [str(c) for c in classes]
    if proba is not None and not classes:
        raise ValueError("proba needs classes, the classes of its columns")
    given = list(classes)
    extra = sorted((set(y_true) | set(y_pred)) - set(classes))
    classes = classes + extra if classes else extra
    per_class = class_scores(y_true, y_pred, classes)
    if proba is not None:
        per_class = with_ranking(per_class, y_true, proba, given)
    return {
        "n": len(y_true),
        "classes": classes,
        "overall": scores(y_true, y_pred),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }


def report(y_true, y_pred) -> str:
    """The classification report of scikit-learn, as text"""
    return classification_report(y_true, y_pred, zero_division=0)
