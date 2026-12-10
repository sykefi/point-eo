"""Classification metrics. Everything returned here can be written as JSON"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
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


def evaluate(cv) -> dict:
    """Metrics of a CrossValidation.

    "overall" pools the predictions of all folds, "fold_mean" and "fold_std"
    summarise the scores of the single folds. The confusion matrix has counts,
    with true classes in rows and predicted classes in columns, both in the
    order of "classes".
    """
    folds = [scores(fold.y_true, fold.y_pred) for fold in cv.folds]
    return {
        "classes": cv.classes,
        "overall": scores(cv.y_true, cv.y_pred),
        "fold_mean": {k: float(np.mean([f[k] for f in folds])) for k in folds[0]},
        "fold_std": {k: float(np.std([f[k] for f in folds])) for k in folds[0]},
        "folds": folds,
        "per_class": class_scores(cv.y_true, cv.y_pred, cv.classes),
        "confusion_matrix": confusion_matrix(
            cv.y_true, cv.y_pred, labels=cv.classes
        ).tolist(),
    }


def evaluate_predictions(y_true, y_pred, classes=None) -> dict:
    """Metrics of predictions on data that the model was not trained on.

    Labels are compared as strings. `classes` fixes the order of the classes in
    the result, usually `model.classes`; labels in `y_true` or `y_pred` that are
    not in it are added at the end, so that nothing is left out of the confusion
    matrix. Without `classes` they are the sorted labels that occur.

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
    extra = sorted((set(y_true) | set(y_pred)) - set(classes))
    classes = classes + extra if classes else extra
    return {
        "n": len(y_true),
        "classes": classes,
        "overall": scores(y_true, y_pred),
        "per_class": class_scores(y_true, y_pred, classes),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }


def report(y_true, y_pred) -> str:
    """The classification report of scikit-learn, as text"""
    return classification_report(y_true, y_pred, zero_division=0)
