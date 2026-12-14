# Backlog

Ideas and open items left over from the 0.2.0 rewrite. The analysis and plans that produced 0.2.0 were removed once everything in them was done; the bug list and the reasoning are in git history (`docs/plans/claude/`, up to `d7cae86`). Nothing here is committed work.

## Release

Checklist for 0.2.0 (the rules behind it are in `CLAUDE.md`):

1. On `dev`: update this section and the status in `CLAUDE.md`. The changelog is dated 2026-12-14; change the date if the release is on a later day. Ideally try the commands of `docs/demo.md` on Windows (not done in the release check of 2026-12-14).
2. `pixi run lint`, `format-check`, `typecheck` and `test`; commit, `git push origin dev` and wait for CI.
3. `git remote add upstream git@github.com:sykefi/point-eo.git` (once), `git fetch upstream`; `git log --oneline dev..upstream/main` must print nothing.
4. Open the pull request and merge it with a merge commit:
   ```bash
   gh pr create --repo sykefi/point-eo --base main --head mikkoim:dev --title "Release 0.2.0" --body "See changelog.md"
   gh pr checks <number> --repo sykefi/point-eo --watch
   gh pr merge <number> --repo sykefi/point-eo --merge
   ```
5. Tag and release right away, with the 0.2.0 and unreleased 0.1.1 sections of the changelog as notes:
   ```bash
   awk '/^## 0.1.0/{exit} {print}' changelog.md > /tmp/notes.md
   gh release create v0.2.0 --repo sykefi/point-eo --target main --title v0.2.0 --notes-file /tmp/notes.md
   ```
6. In a new virtual environment, `pip install git+https://github.com/sykefi/point-eo@v0.2.0`; `point-eo --version` must print `point-eo 0.2.0`.
7. Bring the fork level, so that its `dev` and `main` and `sykefi` `main` are the same commit:
   ```bash
   git fetch upstream --tags
   git switch main && git merge --ff-only upstream/main && git push origin main
   git switch dev && git merge --ff-only main && git push origin dev
   ```

Other:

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
- **Importance:** grouped permutation for correlated neighbouring bands; `n_jobs` for `SequentialFeatureSelector`.
- **Sampling output:** GeoParquet beside the GeoPackage, without its limits on column names and count (needs `pyarrow`).
- **Model format:** `skops` instead of pickle (pickles execute code when loaded). Add `nodata` and the `dropna` policy to the `ModelBundle` once something records them, so that `predict` can warn when it differs from training (today the user must repeat `--dropna`).
- **Faster inference, only if a benchmark calls for it:** `float32` input, ONNX or `treelite`.

## Code quality

- Type hints are thin on older functions (`model` and `class_table` parameters), so `ty` infers little there. Annotate when touching them.
