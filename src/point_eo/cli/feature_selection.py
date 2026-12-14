"""
Compares feature importances of a training table
"""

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
)

ALIASES = {"--n_features": "--n_features_to_select"}

logger = logging.getLogger(__name__)


def add_args(subparser):
    parser = subparser.add_parser(
        "feature_selection",
        help="Compare the importance of the features of a training table",
        description="Ranks the features of a training table by permutation "
        "importance and optionally selects some of them sequentially.",
    )
    parser.set_defaults(func=main)
    add_table_args(parser)
    add_cv_args(parser)
    parser.add_argument(
        "--sequential_feature_selector",
        action="store_true",
        help="Runs the SequentialFeatureSelector from sklearn. "
        "Set --direction and --n_features_to_select",
    )
    parser.add_argument(
        "--n_features_to_select",
        type=positive_int,
        help="parameter n_features_to_select for SequentialFeatureSelector. "
        "Default auto, half of the features",
    )
    parser.add_argument(
        "--direction",
        choices=["forward", "backward"],
        default="forward",
        help="parameter direction for SequentialFeatureSelector. Default forward",
    )


def main(args):
    uid = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    out_folder = Path(args.out_folder)
    out_folder.mkdir(parents=True, exist_ok=True)
    log_file = out_folder / f"{args.out_prefix}__{Path(args.input).stem}__{uid}.log"
    with log_handlers(log_file=log_file):
        run(args)
        logger.info("\nSaved the results to %s", log_file)


def run(args):
    from point_eo import evaluation, training
    from point_eo.importance import importance_ranking
    from point_eo.selection import select_features

    table, _ = load_table(args)
    feature_names = table.feature_names
    X = table.features.to_numpy()
    y = table.target.to_numpy()

    model = training.build_random_forest(random_state=args.random_seed)
    logger.info("Cross-validating a baseline Random Forest classifier, 5 folds")
    groups = cv_groups(args, table)  # the same folds for both methods
    cv = training.cross_validate(
        model,
        X,
        y,
        n_splits=5,
        random_state=args.random_seed,
        importance_repeats=10,
        groups=groups,
    )
    metrics = evaluation.evaluate(cv)
    logger.info(
        "%.2f f1_weighted with a standard deviation of %.2f over the folds",
        metrics["fold_mean"]["f1_weighted"],
        metrics["fold_std"]["f1_weighted"],
    )

    logger.info("REFERENCE PERMUTATION IMPORTANCE")
    logger.info("Mean over 5 held-out folds and 10 repetitions")
    logger.info(importance_ranking(cv.folds, feature_names).to_string(index=False))

    if args.sequential_feature_selector:
        logger.info("\n\n### SEQUENTIAL FEATURE SELECTION ###")
        n_features = args.n_features_to_select or "auto"
        logger.info(
            "SequentialFeatureSelector with %s features. Direction: '%s'",
            n_features,
            args.direction,
        )
        logger.info("Fitting selector...")
        selected = select_features(
            model,
            X,
            y,
            feature_names,
            n_features=n_features,
            direction=args.direction,
            groups=groups,
            random_state=args.random_seed,
        )
        logger.info("Selected features:")
        for i, feature in enumerate(selected, start=1):
            logger.info("%d\t%s", i, feature)
