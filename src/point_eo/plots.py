"""Figures of the training results.

The functions return a `Figure` that is not registered with pyplot: save it
with `savefig`, nothing needs to be closed.
"""

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure


def class_scores_figure(
    metrics: dict, *, title: str = "", fonts: tuple[int, int, int] = (12, 10, 10)
) -> Figure:
    """Scores and support of every class, from the dict of `evaluation.evaluate`.

    fonts: sizes of the axis labels, class names and legend
    """
    label_size, name_size, legend_size = fonts
    table = pd.DataFrame(metrics["per_class"]).T
    table = table.sort_values("support", ascending=False, kind="stable")
    x = np.arange(len(table))

    fig = Figure(figsize=(12, 5))
    support_axis = fig.subplots()
    axis = support_axis.twinx()
    support_axis.bar(x, table["support"], alpha=0.2)
    axis.plot(x, table["f1"], "ro", label="f1-score")
    axis.plot(x, table["precision"], "g*", label="precision", alpha=0.5)
    axis.plot(x, table["recall"], "b*", label="recall", alpha=0.5)
    axis.vlines(x, table["f1"], table["precision"], "g")
    axis.vlines(x, table["f1"], table["recall"], "b")

    overall = metrics["overall"]
    for key, color, style, label in [
        ("f1_weighted", "r", "--", "weighted f1-score"),
        ("f1_macro", "r", "-.", "macro f1-score"),
        ("accuracy", "b", "--", "accuracy"),
    ]:
        axis.hlines(
            overall[key], 0, len(table), color=color, linestyle=style, label=label
        )

    support_axis.set_xticks(
        x,
        table.index,
        rotation=45,
        ha="right",
        rotation_mode="anchor",
        fontsize=name_size,
    )
    axis.set_ylabel("Score", size=label_size)
    support_axis.set_ylabel("Support", size=label_size)
    support_axis.tick_params(axis="y", labelsize=label_size)
    axis.tick_params(axis="y", labelsize=label_size)
    fig.legend(bbox_to_anchor=(1.15, 0.8), prop={"size": legend_size})
    axis.set_title(title)
    return fig


def confusion_figure(
    metrics: dict, *, title: str = "", fonts: tuple[int, int, int] = (18, 10, 18)
) -> Figure:
    """Confusion matrix as percentages of each true class.

    fonts: sizes of the numbers, class names and axis labels
    """
    number_size, name_size, label_size = fonts
    counts = np.array(metrics["confusion_matrix"], dtype=float)
    totals = counts.sum(axis=1, keepdims=True)
    percent = 100 * np.divide(
        counts, totals, out=np.zeros_like(counts), where=totals > 0
    )

    fig = Figure(figsize=(15, 15))
    ax = fig.subplots()
    sns.heatmap(
        percent,
        annot=True,
        annot_kws={"size": number_size},
        fmt=".0f",
        cmap="YlGnBu",
        xticklabels=metrics["classes"],
        yticklabels=metrics["classes"],
        mask=percent == 0,
        square=True,
        cbar=False,
        ax=ax,
    )
    ax.set_ylabel("True label", size=label_size)
    ax.set_xlabel("Predicted label", size=label_size)
    ax.tick_params(length=0)
    for labels in (ax.get_xticklabels(), ax.get_yticklabels()):
        for label in labels:
            label.set(rotation=45, ha="right", rotation_mode="anchor", size=name_size)
    ax.set_title(title)
    return fig


def importance_figure(importances: pd.DataFrame, *, title: str = "") -> Figure:
    """Boxplot per feature of a table with the columns "variable" and "value" """
    features = importances["variable"].nunique()
    fig = Figure(figsize=(5, max(3, features // 3)))
    ax = fig.subplots()
    sns.boxplot(data=importances, x="value", y="variable", ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig
