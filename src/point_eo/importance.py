"""Feature importance"""

from contextlib import contextmanager

import pandas as pd
from sklearn.inspection import permutation_importance


@contextmanager
def single_job(model):
    """Sets n_jobs of the model to 1, to parallelise one level only"""
    if "n_jobs" not in model.get_params(deep=False):
        yield
        return
    n_jobs = model.n_jobs
    model.set_params(n_jobs=1)
    try:
        yield
    finally:
        model.set_params(n_jobs=n_jobs)


def permutation_scores(
    model, X, y, *, n_repeats: int = 10, random_state: int | None = None
):
    """Drop in weighted F1 when a feature is shuffled, (features, repeats).

    Compute it on data the model has not been fitted on.
    """
    with single_job(model):
        result = permutation_importance(
            model,
            X,
            y,
            n_repeats=n_repeats,
            random_state=42 if random_state is None else random_state,
            n_jobs=-1,
            scoring="f1_weighted",
        )
    return result.importances


def importance_frame(folds, feature_names: list[str]) -> pd.DataFrame:
    """Permutation importances of cross-validation folds as a long table.

    Columns: repetition, variable (the feature), value, fold. Folds without
    importances are skipped.
    """
    return pd.concat(
        pd.DataFrame(fold.importances.T, columns=feature_names)
        .rename_axis("repetition")
        .reset_index()
        .melt(id_vars="repetition")
        .assign(fold=i)
        for i, fold in enumerate(folds)
        if fold.importances is not None
    )


def importance_ranking(folds, feature_names: list[str]) -> pd.DataFrame:
    """Features by mean importance over the held-out folds and repetitions"""
    frame = importance_frame(folds, feature_names)
    ranking = frame.groupby("variable", sort=False)["value"].mean()
    return (
        ranking.rename("importance")
        .rename_axis("feature")
        .reset_index()
        .sort_values("importance", ascending=False, ignore_index=True)
    )
