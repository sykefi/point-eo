# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

`point-eo` is a CLI and Python library for training classifiers on point-sampled Earth observation data and running them over large rasters.

## Environment

The environment is managed with pixi; everything is configured in `pyproject.toml` and locked in `pixi.lock`. GDAL comes from conda-forge. The Python `osgeo` bindings are optional: only `postprocess.write_attribute_table` imports them, and it does nothing without them.

Runtime dependencies are listed twice (with lower bounds; on 2026-12-13 the fast tests passed at them on Python 3.10; geopandas is `>=1.0` because of `union_all`; `pyogrio>=0.7.2` is geopandas' own bound and has the layer metadata (checked on 0.7.2); `rioxarray` and `xarray` are only the `notebook` extra in `[project]`, `dask` and `scipy` are not used): `[project] dependencies` (for pip users, without GDAL) and `[tool.pixi.dependencies]` (conda-forge, takes precedence). Add new ones to both.

`ipykernel` (conda-forge, `[tool.pixi.feature.dev.dependencies]`, also in the `notebook` extra) lets VS Code run `docs/demo_notebook.ipynb`: after `pixi install`, pick the interpreter `.pixi/envs/default/bin/python` as the kernel.

Neither Python nor the dependencies have an upper version limit; the pixi environment has Python 3.12, and on 2026-12-13 the fast tests passed on 3.13 and 3.14. Tests train their own models, so do not commit pickles.

## Commands

```bash
pixi install
pixi run point-eo --help
pixi run point-eo <command> --help

pixi run test                                          # all tests
pixi run pytest -m "not slow"                          # synthetic data only, fast
pixi run pytest tests/test_predict.py::test_prediction_runs  # single test

pixi run python benchmarks/benchmark_predict.py        # workers and tile sizes on the demo raster
```

```bash
pixi run lint            # ruff check .
pixi run format          # ruff format . (format-check only checks)
pixi run typecheck       # ty check src
```

ruff (rules `E,F,I,B,UP,PTH,NPY,PD,SIM,RUF`, line length 88, `py310`; configured in `pyproject.toml`) checks and formats the whole repository, tests and notebook included. ty checks `src/` only and must stay clean: rasterio has no type stubs, so a few false positives carry a targeted `# ty: ignore[rule]` with the reason (`make_window` in `inference.py` wraps `Window(...)` for that). The first `ruff format` pass is listed in `.git-blame-ignore-revs` (`git config blame.ignoreRevsFile .git-blame-ignore-revs`). CI (`.github/workflows/test.yml`) runs a `lint` job (ruff and ty, Linux), `pixi run test` on Linux and Windows, and a `wheel` job that pip installs the built wheel in a plain Python 3.12 and 3.14 (Linux and Windows) and runs the fast tests on it.

## Tests

- `tests/conftest.py` generates a small raster (in `EPSG:32635`, not the CLI default), points, a training table and a model. `run_cli(...)` calls `cli.main` with a list of arguments. `save_samples` writes a table as a `sample_raster` GeoPackage; `CSV_ARGS` are the flags `analysis` needs for a CSV with a `target` column (target, features, `--cv random`), and `BLOCK_ARGS` a block size for the 640 x 480 m raster (the 10 km default gives one block). Add new behaviour tests on these, not on the demo data.
- Known bugs are `xfail(strict=True)` tests: remove the mark together with the fix. There are none at the moment.
- `test_training.py` covers `analysis` and `feature_selection`, `test_splits.py` `--target`/`--features` and `--cv` on CSV, `test_geopackage.py` the GeoPackage of `sample_raster`, how the commands read it and the default spatial blocks, `test_bands.py` which raster bands a model reads, `test_pipeline.py` the commands chained with default arguments (plus `--block_size`).
- `test_sampling.py` covers the library side of `sample_raster` and `set_band_descriptions`; `test_sample_raster.py` the command.
- `test_model.py` covers the bundle: what `analysis` stores, wrapping bare classifiers, class tables, and the checks `predict` makes.
- `test_predict_points.py` covers `predict_points` and `evaluate_predictions`; `test_mask.py` the masks in `sample_raster` and `predict_raster` (and the commands); `test_ranking.py` the probabilities of the cross-validation (`Fold.proba`, `predictions.csv`), `ranking_scores` and `group_bootstrap`.
- `test_predict.py` tests the command (only its `predict()` helper depends on the output format), `test_inference.py` and `test_class_outputs.py` the library behind it, `test_postprocess.py` `postprocess_prediction` and `set_band_description`.
- `test_api.py` covers the public API and `__version__`.
- `tests/test_all.py` (marked `slow`) are smoke tests on the demo data that only check that nothing raises. They sample the demo table themselves.
- Tests write only to temporary directories.

## Architecture

Library code is in `src/point_eo/`, commands in `src/point_eo/cli/`. `__init__.py` is the public API (`__all__`): names are imported lazily through `__getattr__`, so add a new public name to `_PUBLIC` there, and keep heavy imports out of its top level (`tests/test_api.py` checks this). `__version__` is read from the installed package's metadata; the version lives only in `pyproject.toml`, and an editable install must be reinstalled (`pixi install`) to see a change. The library uses `logging` and raises exceptions; the commands print and set up log handlers (`cli/common.py: log_handlers`).

- `inference` (`predict_array`, `predict_raster`) imports `postprocess` (output formats, class codes, COG writing), not the other way round. `predict_points(model, sampled)` predicts the result of `sample_raster` (e.g. a validation set) into a GeoDataFrame (`predicted`, `confidence`, `proba_<class>`); `feature_columns` is `ModelBundle.check_bands` on the sampled raster's descriptions, so `predict_points` reads what `predict_raster` would (also `bands=`); the one exception: a model without `feature_bands` first takes the columns with its feature names (`--band_names`). `evaluation.evaluate_predictions(y_true, y_pred, classes, proba=None)` gives the metrics for such predictions (with `proba`, also `ranking_scores`: per class prevalence, average precision, ROC-AUC). `evaluation.group_bootstrap(groups, statistic)` gives a percentile interval resampling whole groups (field sites). Library only: there is no command for them yet.
- `masks` (`check_mask_grid`, `read_mask`, `sample_mask`, `open_mask`): a one band mask raster on the grid of the input, nonzero and not nodata = inside. `predict_raster(mask=)` reads the mask window *before* the data and skips a tile with no pixels inside (the point is a national raster with a small domain); `sample_raster(mask=)` drops points outside it before the duplicates are decided (`SampledPoints.outside_mask`). A different grid is an error, a different CRS name only warns (EPSG:3067 and 25835 are the same grid). The mask file is in the tile manifest.
- `sampling` (`sample_raster` returns `SampledPoints`; `sample_points` reads the pixels with `read_pixels`: every block with points once, one band at a time, never `src.sample` per point, which re-reads blocks on large rasters, and logs progress with an estimate every `PROGRESS_SECONDS`), `selection` (`select_features`), `model` (`ModelBundle`, `load_model`: what `analysis` saves and `predict` checks), `tables` (read and check training tables: target, features, extra columns, `feature_bands` and `raster_descriptions` from the GeoPackage layer metadata `TARGET_KEY`/`BANDS_KEY`/`DESCRIPTIONS_KEY`; also `default_feature_names`; light imports, geopandas and pyogrio only inside functions), `training` (random forest, cross-validation, `spatial_blocks`), `evaluation` (metrics as JSON-ready data), `plots` (returns `matplotlib.figure.Figure`, no pyplot), `importance` (permutation importance, `importance_frame`, `importance_ranking`). `postprocess.set_band_descriptions` renames bands. A class table (`code,name[,label][,color]`, `read_class_table`) maps the training label `name` to a code; `label` is the name shown in the class raster, `_classes.csv` and the QML (default `name`), and `ClassEntry` has the fields `code, name, color, label`. The command modules only parse arguments, call the library and write files.

`cli/__init__.py` collects the modules in `COMMANDS`; a new command is added there. Each module has `add_args(subparsers)`, which sets `func`, and may have `ALIASES = {old_flag: new_flag}` for deprecated spellings. **Command modules import only the standard library and `cli.common` at the top**; heavy imports go inside functions (`test_cli.py` checks this). Abbreviated arguments are disabled.

The commands form a pipeline connected only by files:

1. `sample_raster`: point geometries (`--points`) + raster (+ optional `--mask`) → one GeoPackage in the raster CRS with all point attributes and a column per band; layer metadata names the target and the bands in raster order and holds the raster's own band descriptions (`tables.TARGET_KEY`, `BANDS_KEY`, `DESCRIPTIONS_KEY`). `--minimal` keeps only target and bands, `--csv` also writes a CSV (same columns plus `x`, `y`), `--shp` also a Shapefile. Default band names are the raster's band descriptions, else `band0..` (missing or not unique, ignoring case). Names are checked before the pixels are read (`sampling.name_columns`): case-insensitive clashes (a band with the name of an attribute), `fid`/`geom`, the 2000 column limit; an attribute `fid` is renamed to `fid_original`. Points are reprojected to the raster CRS. Dropped, in order: points outside the raster or on nodata, with a missing target or band value, and points sharing a pixel with an earlier one (`resolve_duplicates`: same target → first kept; different targets → `--duplicates error|first|drop_conflicts|keep`, default `error`; decided after the other drops, by raster row/col). **A pixel is nodata when *any* band is** (`--dropna any`, default; `all` restores the 0.1 rule); `--nodata VALUE` replaces the raster's nodata. Policy code is in `nodata.py`; `cli.common.add_nodata_args` is shared with `predict`, and `NODATA_POLICIES` and `sample_raster.DUPLICATES` duplicate the library tuples because commands may not import numpy (`test_cli.py` checks they match).
2. `analysis`: GeoPackage or CSV → a run folder `<out_folder>/<prefix>__<table>__<time>/` with `model.pkl` (a pickled `ModelBundle`: the forest refit on all data, class and feature names, `feature_bands`, `raster_descriptions`, optional class table from `--class_table`, versions, metadata), `label_map.txt` (`bundle.classes`, one per line), `metrics.json` (per class also `prevalence`, `average_precision`, `roc_auc`), `predictions.csv` (the out-of-fold `y_true`, `y_pred`, `proba_<class>`, `fold`, `row` and the `extra` columns), figures and `run.log`. All class labels are strings, so numbers sort as text; a missing target is an error.
   - **Target and features are never taken from column positions.** A `sample_raster` GeoPackage supplies them; `--target`, `--features` (names, then `fnmatch` patterns in table order) or `--features_file` override. A CSV, or a GeoPackage without the metadata, needs both. A feature that is not a sampled band gets `None` in `feature_bands`: `analysis` warns and `predict` refuses.
   - `--cv spatial_blocks` is the default (`cli.common.add_cv_args`, `cv_groups`, `block_coordinates`): `--block_size` squares, 10 km for a GeoPackage (coordinates from the geometry, a geographic CRS projected with `estimate_utm_crs`), required for a CSV with `--x_column`/`--y_column` (default `x`, `y`; rejected for a GeoPackage). `--cv group --group_column`, `--cv random`. The split columns are `TrainingTable.extra`, never features. `cross_validate` warns when a class is in fewer groups than folds; fewer groups than folds is an error. `feature_selection` uses the same groups for its baseline and for the sequential selector (`select_features(groups=)`).
   - Memory on large tables is set by the trees: `--max_depth`, `--min_samples_leaf`, `--max_samples` (`cli.common.sample_size`: an integer count or a fraction in (0, 1)), `--n_estimators` and `--no_permutation_importance`; `cross_validate` deletes each fold's model before the next. The defaults are scikit-learn's. The out-of-memory case that prompted these (386k rows, 47 features, 17 classes, `--cv spatial_blocks`) was an estimate, not reproduced or measured.
   - `feature_selection` is a side branch that only reports on feature importance (flat output files; permutation importance on held-out cross-validation folds, optional sequential selection).
3. `predict`: pickle + raster (a bundle or a bare fitted classifier, which is wrapped; differing band descriptions or library versions warn). `ModelBundle.check_bands` picks the bands that are read (and on which nodata is judged): `--bands` / `bands=` if given; else for a model with `feature_bands` and `raster_descriptions` (the *training raster's* descriptions, not the feature names, which `--band_names` may change): the training numbers if the descriptions are there, else all found once elsewhere → by name, else if some needed one is at another position → error, else the training numbers with a warning (chosen over an error so that another year's composite works). A model without stored descriptions reads `feature_bands`; without those, by feature name in the descriptions, else from default `band<N>` names, else all bands in order with an equal count. The bands read are in the tile manifest. `predict_array` takes exactly the features' bands → Cloud Optimized GeoTIFFs `_C` (probabilities), `_S` (class codes) and `_M` (confidence), plus `_classes.csv` and `_S.qml`, named `<raster>__<model>` (a `model.pkl` is named after its folder). Pixel windows are classified in threads, each writing a tile to `<name>_tiles`; a rerun reuses the tiles if `manifest.json` matches, so bump `TILE_FORMAT` in `inference.py` when tile contents change. `--dropna`/`--nodata` as in `sample_raster` (the manifest records `dropna`; use the same policy as in training). `--mask` as in `sample_raster` (the manifest records the mask file, size and mtime). The grid and CRS are the input's (cropped to the bounds of `--extent`). Existing outputs are not replaced without `--overwrite`.
4. `postprocess_prediction` makes `_S` and `_M` again from a `_C` raster; `set_band_description` renames bands from a label map. Both are optional.

Band order of `_C` equals label map order (`model.classes_`). Values in `_S` are class codes: numbered from 1 with digit-only names in numeric order, or from `--class_table`. Probabilities and confidence are integers with a band scale (`uint8`: 0–254, nodata 255).

Permutation importance in `analysis` and `feature_selection` is always seeded with 42, not with `--random_seed`.

## Status and decisions

The 0.2.0 rewrite is finished; the analysis and plans behind it were removed (git history, `docs/plans/claude/`, up to `d7cae86`, has the bug list `B1`–`B35` and the reasoning). `docs/backlog.md` has the 0.2.0 release checklist and what else is left: testing the guide's commands in CI and some optional features.

A release check on 2026-12-14 (`0666455`) passed: lint, types, all tests, the built wheel, the commands of the README quickstart and `demo_command_unix.md`, and the notebook's code cells. The changelog is dated 2026-12-14. Not done yet: the merge into `sykefi` and the tag.

`docs/plans/geopackage-and-spatial-cv.md` (GeoPackage output, explicit `--target`/`--features`, band selection in `predict`, spatial blocks by default) was implemented on 2026-12-14, with all its proposals accepted. `docs/plans/notes.md` holds the user's own ideas.

Decided: 0.x releases may break compatibility (1.0.0 timing is open); old `.pkl` models need not keep loading; from 0.2.0 all class labels are treated as strings, with numbered codes in the class raster; output formats may change with a warning that they differ from 0.1.0. The demo keeps its area and CORINE points; all other demo and test data can be replaced. The demo's `corine` values are values of the Finnish 20 m Corine 2018 raster; `data/demo_classes.csv` names them. The demo raster is the Syke 2018 mosaic window in `EPSG:3067`, nodata 0 declared, no masking (the service has data outside Finland). It is not tracked: `pixi run demo-data` (`data/make_demo_raster.py`, needs a network, leaves an existing file alone) downloads it, `pixi run test` depends on that task, and `tests/test_all.py` skips without the raster. `docs/make_figures.py` draws the figures of `demo.md` from a demo run. The notebook writes `docs/predict_output/` (ignored). The README keeps the `sykefi/point-eo` URL. `../fingeo-dev` has fetchers for Finnish data; do not add it as a dependency.

Releases are tagged `vX.Y.Z` on `sykefi/point-eo`, the upstream of the `origin` fork. Its only tag is `v0.1.0`; 0.1.1 was never merged there or tagged, and the next release is 0.2.0. All features of 0.2.0 are in (2026-12-14).

A release is one pull request from the fork's `dev` to `sykefi` `main`, merged with a merge commit (squash or rebase would make `dev` diverge and change the commit listed in `.git-blame-ignore-revs`), tagged with a GitHub release right after, and then fast-forwarded back into the fork's `main` and `dev`. Do not commit directly to `sykefi` `main`, small README fixes included. The README install line stays unpinned: it installs `sykefi` `main`. The commands are in `docs/backlog.md`.

## Documentation and releases

User-facing command docs are in `docs/demo.md` (`docs/demo_command_unix.md` has the same commands for bash/zsh, with `\` continuations and shell variables for the time-stamped run folder; keep it in step with `demo.md`; plus `docs/docs_fin.md`, a short Finnish quick start, and a Python API notebook, `docs/demo_notebook.ipynb`, which calls `predict_points`, `predict_array` and `predict_raster`; no Jupyter in the environment, so check it by executing its code cells). `README.md` starts with a quickstart (plain `point-eo` commands `sample_raster` → `analysis` → `predict` with placeholder file names; no installation steps or `pixi run`) and has a Mermaid diagram of the pipeline as its overview; keep both in step with the commands. Release notes go in `changelog.md`, with the version in `pyproject.toml` only. The notebook imports from `point_eo` (the public API) and trains with the library. Work happens on `dev` and is merged to `main` by pull request.

## Other instructions

Update CLAUDE.md after every session.
Ask clarifying questions before committing to an implementation.
Do not add Claude to commits.
