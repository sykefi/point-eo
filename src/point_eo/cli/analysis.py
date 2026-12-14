"""
Cross-validates and fits a random forest on a training table
"""

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

from point_eo.cli.common import (
    add_cv_args,
    add_table_args,
    cv_groups,
    load_table,
    log_handlers,
    positive_int,
    sample_size,
)

logger = logging.getLogger(__name__)


def font_sizes(value: str) -> tuple[int, int, int]:
    try:
        sizes = tuple(int(size) for size in value.split(","))
    except ValueError:
        sizes = ()
    if len(sizes) != 3:
        raise argparse.ArgumentTypeError(
            f"must be three numbers like 12,10,10, not {value}"
        )
    return sizes


def add_args(subparser):
    parser = subparser.add_parser(
        "analysis",
        help="Evaluate and train a random forest on a training table",
        description="Cross-validates a random forest on a training table, saves "
        "metrics and figures, and fits the final model on all the data. Each run "
        "gets its own folder <out_folder>/<out_prefix>__<table>__<time>.",
    )
    parser.set_defaults(func=main)
    add_table_args(parser)
    add_cv_args(parser)
    parser.add_argument(
        "--n_splits",
        type=positive_int,
        default=5,
        help="The number of cross-validation folds. If set as 1, calculates a single "
        "train-test split with 20 %% for testing: of the blocks or groups, or with "
        "--cv random of the rows, stratified. Default 5",
    )
    parser.add_argument(
        "--no_permutation_importance",
        action="store_true",
        help="Do not calculate permutation importances",
    )
    parser.add_argument(
        "--save_permutation_importance",
        action="store_true",
        help="Also save the permutation importances as a table",
    )
    parser.add_argument(
        "--classification_report_fonts",
        type=font_sizes,
        default="12,10,10",
        help="Font sizes of the metrics figure: axis labels, class names, legend. "
        "Default 12,10,10",
    )
    parser.add_argument(
        "--confusion_matrix_fonts",
        type=font_sizes,
        default="18,10,18",
        help="Font sizes of the confusion matrix: numbers, class names, axis "
        "labels. Default 18,10,18",
    )
    parser.add_argument(
        "--class_table",
        help="CSV with the columns code,name[,label][,color] that sets the "
        "values, names and colours of the class rasters of this model. Stored in "
        "the model; predict --class_table overrides it. Default: classes numbered "
        "from 1",
    )
    parser.add_argument(
        "--n_estimators",
        type=positive_int,
        default=100,
        help="The number of trees in the forest. Default 100",
    )
    parser.add_argument(
        "--criterion",
        choices=["gini", "entropy", "log_loss"],
        default="gini",
        help="The function to measure the quality of a split. Default gini",
    )
    parser.add_argument(
        "--max_depth",
        type=positive_int,
        help="The maximum depth of the trees. Default: no limit",
    )
    parser.add_argument(
        "--min_samples_leaf",
        type=positive_int,
        default=1,
        help="The minimum number of samples in a leaf of a tree. Larger values "
        "(for example 5-20) make the trees smaller, which saves memory and "
        "makes the model file smaller and faster to use. Default 1",
    )
    parser.add_argument(
        "--max_samples",
        type=sample_size,
        help="The number of samples each tree is trained on, drawn with "
        "replacement: a count (100000) or a fraction of the data (0.3). Fewer "
        "samples make the trees smaller and the training faster. Default: as "
        "many as the data has",
    )


def make_run_dir(out_folder: Path, name: str) -> Path:
    """Creates a new folder, numbering it if the name is taken"""
    out_folder.mkdir(parents=True, exist_ok=True)
    path, number = out_folder / name, 1
    while True:
        try:
            path.mkdir()
            return path
        except FileExistsError:
            number += 1
            path = out_folder / f"{name}_{number}"


def main(args):
    timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    run_dir = make_run_dir(
        Path(args.out_folder),
        f"{args.out_prefix}__{Path(args.input).stem}__{timestamp}",
    )
    with log_handlers(log_file=run_dir / "run.log"):
        run(args, run_dir, timestamp)


def run(args, run_dir: Path, timestamp: str):
    import numpy as np

    from point_eo import evaluation, plots, training
    from point_eo.importance import importance_frame
    from point_eo.model import ModelBundle, current_versions
    from point_eo.postprocess import class_entries, read_class_table

    table, removed = load_table(args)
    if table.feature_bands and None in table.feature_bands:
        others = [
            name
            for name, band in zip(table.feature_names, table.feature_bands, strict=True)
            if band is None
        ]
        logger.warning(
            "The features %s are not bands of the sampled raster: the model "
            "cannot predict rasters",
            ", ".join(others),
        )
    class_table = None
    if args.class_table:
        class_table = read_class_table(args.class_table)
        # fail before the training if a class is missing
        class_entries(sorted(table.target.unique()), class_table)
    X = table.features.to_numpy()
    y = table.target.to_numpy()

    model = training.build_random_forest(
        n_estimators=args.n_estimators,
        criterion=args.criterion,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        max_samples=args.max_samples,
        random_state=args.random_seed,
    )
    logger.info("Random forest parameters: %s\n", model.get_params())

    logger.info("Cross-validation")
    cv = training.cross_validate(
        model,
        X,
        y,
        n_splits=args.n_splits,
        random_state=args.random_seed,
        importance_repeats=0 if args.no_permutation_importance else 10,
        groups=cv_groups(args, table),
    )
    metrics = evaluation.evaluate(cv)

    overall, std = metrics["overall"], metrics["fold_std"]
    logger.info("\nOverall results (standard deviation over the folds):")
    logger.info("Accuracy: %.3f (%.3f)", overall["accuracy"], std["accuracy"])
    logger.info(
        "Precision: %.3f (%.3f)",
        overall["precision_weighted"],
        std["precision_weighted"],
    )
    logger.info("F1: %.3f (%.3f)", overall["f1_weighted"], std["f1_weighted"])
    logger.info("Macro F1: %.3f (%.3f)\n", overall["f1_macro"], std["f1_macro"])
    logger.info(evaluation.report(cv.y_true, cv.y_pred))

    title = f"Name: {args.out_prefix}\nDataset: {args.input}\nTimestamp: {timestamp}"
    plots.class_scores_figure(
        metrics, title=title, fonts=args.classification_report_fonts
    ).savefig(run_dir / "metrics.png", bbox_inches="tight")
    plots.confusion_figure(
        metrics, title=title, fonts=args.confusion_matrix_fonts
    ).savefig(run_dir / "confusion.png")
    evaluation.cv_predictions(cv, table.extra).to_csv(
        run_dir / "predictions.csv", index=False
    )

    if not args.no_permutation_importance:
        importances = importance_frame(cv.folds, table.feature_names)
        plots.importance_figure(importances, title=title).savefig(
            run_dir / "permutation_importance.png"
        )
        if args.save_permutation_importance:
            importances.to_csv(run_dir / "permutation_importance.csv", index=False)

    labels, counts = np.unique(y, return_counts=True)
    metrics.update(
        samples=dict(zip(labels.tolist(), counts.tolist(), strict=True)),
        removed_classes=removed,
        features=table.feature_names,
        options={k: v for k, v in vars(args).items() if k not in ("func", "command")},
        versions=current_versions(),
        timestamp=timestamp,
    )
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    # The final model is fitted on all the data
    model.fit(X, y)
    bundle = ModelBundle.from_estimator(
        model,
        feature_names=table.feature_names,
        feature_bands=table.feature_bands,
        raster_descriptions=table.raster_descriptions,
        class_table=class_table,
        versions=metrics["versions"],
        metadata={
            key: metrics[key]
            for key in ("overall", "samples", "removed_classes", "options", "timestamp")
        }
        | {"input": str(args.input)},
    )
    bundle.save(run_dir / "model.pkl")
    (run_dir / "label_map.txt").write_text(
        "".join(f"{name}\n" for name in bundle.classes), encoding="utf-8"
    )
    logger.info("\nSaved the model, metrics and figures to %s", run_dir)
