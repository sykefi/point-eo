## 0.2.0 (unreleased)

0.2.0 brings a lot of breaking changes to `point-eo`. If you have used the library before, you should re-run your pipelines with the new version.

Largest changes:

- `point-eo sample_raster` is much faster now for large rasters and writes a GeoPackage instead of CSV and GeoJSON.
- `point-eo predict` has been completely rewritten. This replaces the tile folder and extra .vrt processing into a single command. This is more robust and much faster for large rasters.
- `point-eo analysis` uses spatial CV by default, and saves a model bundle with necessary metadata. This is good for reproducibility and going back to old experiments.
- Most features were written with LLM-assistance, so a lot of bugs got fixed, there are better tests, and performance has increased a lot.

All changes:

Training:

- Removed: the `tpot_train` command and `analysis --tpot_model`, with the `tpot`, `xgboost` and `setuptools` dependencies. Pickled TPOT pipelines load only if TPOT is installed separately.
- Removed: `feature_selection --logistic_regression_coefficients`. The coefficients were unstable with correlated bands and not comparable between classes, which the output did not show.
- `analysis` and `feature_selection` read CSV tables as comma separated with a decimal point. Before, the defaults were `;` and `,`: for such tables add `--separator ";" --decimal ","`.
- A table with one column, or with a feature that is not a number, is an error that names the problem.
- `analysis` writes each run into its own folder `<out_folder>/<out_prefix>__<table>__<time>/` with `model.pkl`, `label_map.txt`, `metrics.json`, `metrics.png`, `confusion.png`, `permutation_importance.png`, `predictions.csv` and `run.log`.
- `metrics.json` is new. The results are also reported with their standard deviation over the folds and with macro F1, and a class with fewer samples than folds gives a warning.
- **The target and features are no longer taken from column positions.** A GeoPackage from `sample_raster` records them; a CSV needs `--target` and `--features` (in `read_table` too). `--features` takes names or patterns such as `"B*"`, and `--features_file` reads them one per line.
- **Cross-validation is by spatial blocks by default** (before: random folds), so that close-by points do not inflate the scores: `--cv spatial_blocks` with `--block_size`, 10 km for a GeoPackage, whose geometry gives the coordinates (a geographic CRS is projected to UTM). A CSV needs `--block_size` and the columns `x` and `y` (`--x_column`, `--y_column`), or `--cv random`. `--cv group` (with `--group_column`) keeps whole groups in each fold. The block size and the number of blocks are printed, and a class in fewer blocks than folds gives a warning. The columns used for the split are not features.
- New: `analysis --min_samples_leaf` and `--max_samples` (a count of rows or a fraction) make the trees smaller, and cross-validation frees each fold's forest before fitting the next. For training tables large enough to run out of memory; together with `--max_depth`, `--n_estimators` and `--no_permutation_importance`. The defaults are unchanged. Library: `build_random_forest(min_samples_leaf=, max_samples=)`.
- The legend of the metrics figure is no longer cut off.
- Each run has its own log file, without colour codes. The output is no longer coloured.

Nodata and points in the same pixel (**differs from 0.1.x**):

- A pixel is nodata when *any* of its bands is nodata. Before, only when all bands were, and the nodata values of the other bands went into the table and the model as if they were measurements. `--dropna all` in `sample_raster` and `predict` restores the old rule. Use the same in both. Pixels at the edges of mosaics now come out as nodata in `predict`.
- `sample_raster --dropna` takes `any` or `all` (before: a value to drop). The value that marks nodata, instead of that of the raster, is `--nodata VALUE`, as in `predict`. A warning says when the raster declares no nodata value.
- Points in the same pixel are reduced to the first of them if they have the same target. If their targets differ, `sample_raster` stops with a list of them: choose `--duplicates first`, `drop_conflicts` or `keep` (no check, every point stays, as before). Library: `sample_raster(..., nodata=, dropna=, duplicates=)`; `SampledPoints` has `duplicates` and `conflicts`, and `dropped` counts every removed point.
- Tiles written by an earlier version are not reused by `predict`.

Sampling output (**differs from 0.1.x**):

- `sample_raster` writes one GeoPackage in the CRS of the raster, with all attributes of the points, the bands and, as layer metadata, which column is the target and which are the bands. The CSV and the GeoJSON are no longer written by default: `--csv` also writes a CSV with the coordinates `x` and `y`, and `--shp` (which replaced the GeoJSON before) now writes the Shapefile in addition. `--minimal` leaves out the other attributes.
- The bands are named by the band descriptions of the raster, or `band0`, `band1`, ... if these are missing or not unique. Before, the descriptions were ignored.
- A column `fid` of the points is renamed to `fid_original`. Names that a GeoPackage cannot hold, and a band with the name of an attribute (before: it silently replaced the attribute), are errors.
- Library: `sample_raster(minimal=)`, `SampledPoints.save` and `save_csv`; `SampledPoints.points` is in the CRS of the raster, and the points that were passed in are no longer changed. New dependency `pyogrio` (which geopandas already installs).

Sampling large rasters:

- `sample_raster` reads every raster block that has points once, one band at a time in file order, instead of reading each point separately. With points scattered over a large raster the same blocks were read again and again: on a 285 GB, 47 band Erdas Imagine cube on a slow disk this was hours instead of minutes. The values are the same.
- It logs its progress: the number of points, the size and blocks of the raster, and every 10 seconds the band, the share done and the estimated time left.

All commands:

- Old spellings that still work during 0.2.x, with a warning: `sample_raster --input` (now `--points`) and `feature_selection --n_features` (now `--n_features_to_select`).
- Abbreviated arguments are not accepted.
- Dependencies: `dask`, `scipy`, `xarray` and `rioxarray` are no longer required (the package does not import them; `pip install point-eo[notebook]` adds the last two, and `ipykernel`, for the demo notebook), and the remaining ones have lower bounds (geopandas 1.0 or newer). CI installs the built wheel with pip, without conda, and runs the fast tests on it.
- scikit-learn has no upper version limit (before: below 1.6). The pixi environment has 1.9.1.
- Python has no upper version limit (before: below 3.13). The pixi environment has 3.12; CI also installs the wheel on 3.14.
- `--version` and help texts for every command and argument. `--help` starts faster.
- Public Python API: `from point_eo import ModelBundle, load_model, read_table, TrainingTable, sample_raster, SampledPoints, build_random_forest, cross_validate, select_features, predict_array, predict_raster, predict_points, evaluate_predictions, ranking_scores, group_bootstrap, valid_mask, postprocess_raster, set_band_descriptions`. The names are imported on first use, so `import point_eo` stays fast. `point_eo.__version__` comes from the installed package's metadata (`pyproject.toml` is the only place with the version), and is `unknown` when the source tree is not installed. The demo notebook trains a model with the library and uses these names.
- Python modules `point_eo.tables`, `training`, `evaluation`, `plots`, `importance`, `selection` and `sampling` (`sample_raster`, `read_band_names`), and `postprocess.set_band_descriptions`. The command modules are in `point_eo.cli` (before `point_eo.scripts`) and are thin. `python -m point_eo.cli` still works.
- `feature_selection` reports permutation importance on held-out folds (5-fold cross-validation, 10 repetitions), as `analysis` does. Before, it was computed on the data the forest was fitted on, which a forest nearly memorises, so the ranking was biased. The reported F1 comes from the same cross-validation.
- `sample_raster` logs the number of dropped points; `--band_names` and `--rename_target` mismatches are `ValueError`s. `set_band_description` raises if the count of descriptions differs from the bands.
- `predict` names the outputs of a `model.pkl` after its folder.
- `analysis` saves a model bundle (`point_eo.model.ModelBundle`) in `model.pkl`: the classifier with its class names, feature names, class table, library versions and metadata. `predict` rejects a raster that lacks the bands of the model (see "Bands of the model" below), warns if the band descriptions differ from those of the training raster, and warns if scikit-learn or numpy differ from the versions that made the model. A pickled bare scikit-learn classifier still works.
- New: `analysis --class_table`, which stores the codes, names and colours of the class raster in the model. `predict --class_table` and `postprocess_prediction --class_table` override it. The CSV has the columns `code,name[,label][,color]`: `name` is the class label of the training data and `label` the name shown in `_S.tif` (colour table tag, raster attribute table), `_classes.csv` and `_S.qml`. Without `label` the name is shown. `_classes.csv` now has the columns `code,name,label,color` and can be used as a class table.

Bands of the model:

- A model remembers the raster band number of each feature and the band descriptions of the training raster (`ModelBundle.feature_bands`, `raster_descriptions`). `predict` reads only those bands, in the order of the features, and judges nodata on them. If the raster has the descriptions at other positions (another order, more bands, only the needed ones), the bands are found by them; without descriptions, or with different ones, the training band numbers are used with a warning; if only some of the needed bands can be found at other positions, it is an error.
- A model trained from a CSV finds its bands by the feature names in the band descriptions, or by default names (`band0` is band 1), and otherwise by position. A model with a feature that is not a raster band classifies rasters only if `--bands` gives a band for every feature.
- New: `predict --bands 8,7,3` (library: `predict_raster(bands=)`) gives the raster bands to read, in the order of the features.
- `ModelBundle.check_bands` returns the band numbers that are read, and `predict_array` takes the bands of the features. Model format 2; tiles of earlier runs are not reused.

Command line of `predict` and post-processing:

- Removed: `--cell_size`, `--cell_buffer`, `--crs`, `--start_index` and `--calculate_empty`. The raster is processed in tiles whose size (`--tile_size`, in pixels) is chosen automatically, the CRS comes from the input, and an interrupted run continues when the same command is run again.
- New: `--outputs`, `--class_table`, `--workers`, `--memory_mb`, `--tile_size`, `--nodata`, `--assign_crs`, `--overwrite`, `--keep_tiles`.
- `--bit_depth` is 8 or 16.
- `postprocess_prediction` no longer has `--crs`. `--label_map` is optional, and `--class_table` and `--overwrite` are new.

Outputs:

- One Cloud Optimized GeoTIFF per output, instead of a folder of tiles and a `.vrt`. The `gdal_merge.py` step is gone.
- `predict` writes the class (`_S.tif`) and confidence (`_M.tif`) rasters directly.
- Probabilities are `uint8` 0-254 with nodata 255 and a band scale of 1/254 (before: `uint16` 0-255 without nodata). Confidence is stored the same way.
- `_S.tif` holds class codes numbered from 1, or the codes of `--class_table`, with nodata 255, or 65535 if a code is 255 or more (before: positions in the label map starting from 0, nodata 65535). The names are stored in the file, in `_classes.csv` and in a QGIS style, which replaces `_cmap.txt`. A raster attribute table is added when the GDAL Python bindings are installed.
- `postprocess_prediction` does not accept probability rasters made with 0.1.x. Run `predict` again.

Fixes:

- The first pixel column is predicted, nodata pixels are not classified, and the output keeps the CRS and grid of the input.
- With `--extent`, only pixels inside the geometry are classified, instead of every cell that touches it.
- Probabilities are rounded instead of truncated.

Masks and ranking scores:

- New: `sample_raster --mask` and `predict --mask` take a one band raster on the grid of the input (library: `sample_raster(mask=)`, `predict_raster(mask=)`). Points where the mask is 0 or nodata are dropped (`SampledPoints.outside_mask` counts them; they are dropped before the duplicates are decided), and `predict` classifies only the pixels inside. The mask window is read first, so a tile with no pixels inside is not read from the input. Combines with `--extent`. A mask on another grid, or with several bands, is an error; the same grid under another CRS name only warns. The mask file is recorded in the tile manifest, so the tiles of a run with another mask are not reused.
- `analysis` keeps the probabilities of the cross-validation: `predictions.csv` now has `y_true`, `y_pred`, `proba_<class>`, `fold`, `row` and the columns used for the split (such as `x`, `y`). Before, only `y_true` and `y_pred`. `Fold.proba` and `CrossValidation.proba`, `test_index` and `fold_number` hold them, and `evaluation.cv_predictions` makes the table.
- `metrics.json` has `prevalence`, `average_precision` and `roc_auc` for each class (that class against the rest, from the probabilities) in `per_class`. They need no threshold, which suits probabilities used as a map of potential occurrence. They are `null` for a class that is missing or the only one in the tested samples.
- New: `ranking_scores(y_true, proba, classes)`, `evaluate_predictions(..., proba=)` for the same scores of validation points (from `predict_points`), and `group_bootstrap(groups, statistic)`, a bootstrap interval that resamples whole groups, such as field sites, instead of samples.

Other changes:

- New: `predict_points(model, sample_raster(...))` predicts sampled points, such as a validation set, as a GeoDataFrame with `predicted`, `confidence` and `proba_<class>`; the bands are chosen as `predict` chooses them (a model without recorded training bands takes the columns with its feature names first), and `bands=` chooses them by hand. `evaluate_predictions(y_true, y_pred, classes)` returns the metrics and confusion matrix. Library only, no command.
- Python functions `point_eo.inference.predict_array` and `predict_raster`, replacing `create_cell_grid`, `calculate` and `merge_folder`.
- `analysis` and `feature_selection` treat all class labels as strings. Numbers are therefore sorted as text (`1, 10, 2`) in reports and in the label map. A missing target value is an error.
- No command requires the GDAL Python bindings.

Project and demo:

- `pip install` works without conda: the README installs with pip first, and pixi or conda only to get the optional GDAL Python bindings.
- The demo raster `data/s2_2018_lataseno.tif` is no longer in the repository (it is in `.gitignore`). `pixi run demo-data` (or `python data/make_demo_raster.py`) downloads the window of the demo area from the Paituli STAC service (44 MB, once). `pixi run test` does this first, and the tests that need the raster are skipped without it. The raster has data in the whole area: before, the lower left corner (5 % of the pixels, outside Finland) was zeroed and nodata; nothing else changed, and no demo point is in the corner.
- The `corine` values of the demo points are the values of the Finnish 20 m Corine 2018 raster, not the 3-digit CLC codes (for example 23 is broad-leaved forest on mineral soil, 32 moors and heathland, 43 peatbogs, 48 water bodies). `data/demo_classes.csv` is a class table with their English names and colours, used in `demo.md`. The guide's earlier statement that 32 is sparsely vegetated was wrong.
- The figures of `demo.md` are drawn again from the new outputs by `docs/make_figures.py` (matplotlib, not QGIS). `05_32_sparsely_vegetated.png` is now `05_32_moors_and_heathland.png`.

## 0.1.1

Not released separately: these fixes are first released in 0.2.0.

Fixes for commands that gave wrong or missing results without an error. Some outputs differ from 0.1.0. Models do not need to be retrained.

`sample_raster`:

- Points are reprojected to the CRS of the raster. Before, points in another CRS were sampled as zeros.
- Points outside the raster, or on pixels that are nodata in all bands, are dropped from both the `.csv` and the `.geojson`.
- `--dropna 0` works. `--dropna` drops the given value in addition to the raster's nodata.
- `--target` is required. Dots in input file names no longer truncate output names.

`predict`:

- A raster with the wrong number of bands is an error. Before, the run succeeded without producing any tiles.
- Errors from the model or from `gdalbuildvrt` stop the run.
- `--extent` is reprojected to the CRS of the raster.
- Known and not yet fixed: the first pixel column is not predicted, nodata pixels near data are classified, and the output CRS is `--crs` (default `EPSG:3067`) regardless of the input.

Post-processing:

- Pixels without a prediction are nodata in `_S.tif` (65535) and `_M.tif` (0). Before, they were class 0.
- `set_band_description` no longer adds a newline to band names, and requires as many labels as there are bands.
- Colour maps have 60 distinct colours.

`analysis` and `feature_selection`:

- String class labels work.
- `--random_seed` makes the results reproducible. `--no_permutation_importance` and `--n_splits 1` work.
- Logistic regression coefficients are computed on features standardised one by one, so they differ from 0.1.0.
- Fixed crashes with fewer than 3 features, with two classes in logistic regression, and with `--sequential_feature_selector` without `--n_features_to_select`.

Project:

- Running `point-eo` without a command is an error.
- Tests check the outputs using generated data, and run on Linux and Windows in GitHub Actions.
- The environment is managed with pixi (`pixi.lock`). `environment.yaml` is removed.
- All Python dependencies are declared in `pyproject.toml`, with upper limits for `scikit-learn`, `tpot` and `setuptools`.
- The demo raster `data/s2_2018_lataseno.tif` is now in `EPSG:3067` like the demo points, declares 0 as nodata, has named bands and is compressed (72 MB to 42 MB). Pixel values are unchanged.

## 0.1.0:

- Tests
- Moved the project to use pyproject.toml in place of setup.py
- `analysis` has the option for saving the dataframe that produces the permutation importance figure
- `analysis` now saves the predictions into a csv file. This and the update above make it easier to create publication-ready figures.
- NEW `feature_selection` script. Feature importance evaluation with `sklearn` `SequentialFeatureSelector` and linear regression coefficients is implemented.

- more straightforward installation instructions.

## 0.1.dev

- Fixed a unnecessary null raster check in `postprocess_prediction.py`
- `predict` was meant to check the bounds of the `--extent` file and calculate the cell grid from them, so that large rasters could be processed with smaller extents. That code was commented out in the release, so 0.1.x still built the grid from the whole raster (fixed in 0.2.0: the outputs are cropped to the bounds of `--extent`).
- Calculated cells are split to lists of 1000, which should fix the `FileNotFoundError: [WinError 206] The filename or extension is too long` - error.
- Demo extent file and command.

## 0.0.2:

- Fixed error handling for `FileNotFoundError: [WinError 206] The filename or extension is too long: 'E:\\anaconda\\anaconda3\\envs\\point-eo'`. This is caused most likely by file handles running out when the cell size is small and there are a lot of cells to process.

- Default verbosity is now `1`, meaning that only the progress bar is printed.

- Searching for empty cells to speed up calculations used Dask previously. This caused some memory errors in combination with `rasterio.clip`. Parallelization was changed to use `joblib` instead.

- Added printing of array sizes to make it easier to choose `--cell_size`
