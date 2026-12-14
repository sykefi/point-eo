# Backlog

Ideas and open items left over from the 0.2.0 rewrite. The analysis and plans that produced 0.2.0 were removed once everything in them was done; the bug list and the reasoning are in git history (`docs/plans/claude/`, up to `d7cae86`). Nothing here is committed work.

## Release

- Add the last features, then date the changelog, merge `dev` into `sykefi/point-eo` `main` by pull request, tag `v0.2.0` there and give the README an install command pinned to the tag.
- Test the commands of `docs/demo.md` in CI (a shell script that the guide mirrors).
- Open: aim for 1.0.0 once the model bundle and public API have settled.
- Open: rewrite git history to drop the large raster files (about 86 MB packed). Only with the agreement of everyone with a clone or fork, including `sykefi/point-eo`.

## Not verified

- Prediction on a national-scale input or network storage. Benchmarks so far are on the demo raster (8888×7248 at most), where tiles took 58 s with 16 workers.
- Whether QGIS shows class names from the raster attribute table or only from the `.qml`; older QGIS and GDAL versions were not tested.
- Lower bounds in `pyproject.toml`: the fast tests passed at them on Python 3.10 (2026-12-13). The slow tests were not run at the lower bounds, and CI does not test them.

## Features

- **Spatial blocks check:** tell the user whether `--block_size` is larger than the spatial autocorrelation range.
- **Calibration:** optional `CalibratedClassifierCV` and a reliability plot, for users who threshold the confidence raster.
- **Other models:** `--model rf|extra_trees|hist_gbm` and `--tune` with `RandomizedSearchCV` inside the cross-validation folds. The result stays an ordinary scikit-learn estimator. TPOT was removed because its search leaked test data; do not bring that back.
- **Importance:** grouped permutation for correlated neighbouring bands (document the bias until then); `n_jobs` for `SequentialFeatureSelector`.
- **Sampling output:** GeoParquet beside the GeoPackage, without its limits on column names and count (needs `pyarrow`).
- **Model format:** `skops` instead of pickle (pickles execute code when loaded; the docs should say so). Add `nodata` and the `dropna` policy to the `ModelBundle` once something records them, so that `predict` can warn when it differs from training (today the user must repeat `--dropna`).
- **Faster inference, only if a benchmark calls for it:** `float32` input, ONNX or `treelite`.

## Code quality

- Type hints are thin on older functions (`model` and `class_table` parameters), so `ty` infers little there. Annotate when touching them.
