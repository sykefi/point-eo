# GeoPackage samples, explicit features, spatial CV by default

Planned and implemented 2026-12-14. All the proposals below were accepted. The band matching of step 2 was changed the same day: the model also stores the training raster's band descriptions and follows them (see CLAUDE.md).

## Why

- `analysis` infers the target and features from column positions.
- Spatial cross-validation needs extra `x` and `y` columns without a CRS.
- `sample_raster` writes two files (CSV and GeoJSON), and the CSV drops the point attributes, such as a site ID for `--cv group`.

## Decided

- No more position-based target and features. `--target` and `--features` are explicit.
- `sample_raster` writes one GeoPackage by default, with all point attributes. A minimal output (target and bands) is an option.
- `--shp` and a CSV option write those files *alongside* the GeoPackage.
- `analysis` has a default block size of 10 km, printed to the log and the terminal.

## Proposed (accepted)

| # | Proposal | Reason |
|---|----------|--------|
| 1 | The GeoPackage metadata supplies target and features, so no flags are needed for `sample_raster` output. CSV needs both flags | Typing dozens of band names is not practical |
| 2 | GeoPackage geometry is in the raster CRS | Same grid and units as `predict` |
| 3 | Remove `--coords` and the GeoJSON output | The geometry replaces both |
| 4 | Keep 10 km, warn when a class is in fewer blocks than `--n_splits`, use `--block_size 5000` in the demo | See "10 km on the demo data" |
| 5 | Include step 2 (band selection in `predict`) | Without it, explicit features can feed `predict` wrong bands |
| 6 | `predict` judges nodata on the bands the model uses | `sample_raster` still drops points with nodata in any band (`--dropna any`), so training sees a subset of the pixels predicted |
| 7 | `--features` takes wildcards, and `--features_file` reads one name per line | The file has the format of `--band_names` |

## Steps

Each step leaves `pixi run test`, `lint` and `typecheck` passing.

### 1. GeoPackage from `sample_raster` to `analysis`

`sampling.py`, `cli/sample_raster.py`:

- One GeoPackage in the raster CRS with all point attributes. `--minimal`: target, bands and geometry. `--csv`: also a CSV with the same columns as the GeoPackage, plus `x` and `y`. `--shp`: also a Shapefile (field names are cut to 10 characters; `analysis` does not read it).
- Layer metadata (`layer_metadata` of `to_file`, read with `pyogrio.read_info`): the target (after `--rename_target`) and the band names in raster order, which gives each band's number.
- Default band names are the band descriptions of the raster, falling back to `band0...` when they are missing or not unique. Today `sample_raster` ignores descriptions, although `docs/demo.md` suggests otherwise.
- Check the names before reading the raster (see "GeoPackage limits"). Rename an input column `fid` to `fid_original` with a warning. A band with the name of an attribute is an error (today it silently overwrites the attribute).
- Remove `--coords`, `sample_raster(coords=)` and `SampledPoints.coords`. Replace `test_sample_raster_coords`.

`tables.py`, `cli/common.py`:

- Read `.gpkg` (today it is rejected). Take target and features from the metadata; the flags override them. Log both.
- Without metadata (CSV, hand-made or re-saved GeoPackage), `--target` and `--features` are required, and the error lists the columns.
- `--features`: comma separated names; an exact name is matched first, then `fnmatch` patterns, expanded in table column order. `--features_file`: one name per line, blank lines skipped. The two flags exclude each other.
- Document double quotes for patterns: Windows `cmd` keeps single quotes.
- Update the tests that run `analysis` or `feature_selection` on a CSV without the flags: `test_pipeline.py` (chains on `*.csv`), `test_training.py`, `test_model.py`, `test_ranking.py`, `test_splits.py`, `test_cli.py` (check) and the slow `test_all.py` (table in `tests/data/analysis/`). A helper in `conftest.py` that writes a GeoPackage with metadata would spare most of them the flags.

### 2. Band selection in `predict`

- `ModelBundle` gets `feature_bands` (raster band number of each feature, default `None`, so old pickles still load). Bump `model.FORMAT`.
- A feature that is not a sampled band: `analysis` warns that the model cannot predict rasters, and `predict` refuses.
- `read_window` passes `indexes=` to `src.read`; `check_bands` requires the highest number to exist instead of an equal count; `plan_tiles` gets the number of selected bands.
- Bump `TILE_FORMAT`: the manifest has the model hash, but matching by description can change which bands an existing model reads.
- `predict_points` / `feature_columns`: follow the same rules, including a subset of default `band0...` names.
- Without `feature_bands`: match the band descriptions by name, otherwise use the position and warn.

### 3. Spatial blocks by default

- `--cv` defaults to `spatial_blocks` in `analysis` and `feature_selection`; `--block_size` defaults to 10 000 m for GeoPackage input.
- Print the block size and the number of blocks with points.
- Geographic CRS: compute the blocks in `estimate_utm_crs()`.
- CSV input has no CRS: it needs the coordinate columns (`--x_column`, `--y_column`) and `--block_size`, or `--cv random`.
- Too few blocks for the folds stays an error that suggests smaller blocks.
- The synthetic test raster is 640 x 480 m, so tests that use default arguments need `--block_size` or `--cv random`. Set it in one place, such as the helper of step 1.

### 4. Docs

`docs/demo.md`, `demo_command_unix.md`, `docs_fin.md`, `demo_notebook.ipynb` (execute its cells), `make_figures.py`, `changelog.md` (breaking changes), `CLAUDE.md`, and the "Sampling output" item in `backlog.md`.

## Findings behind the plan (2026-12-14)

### GeoPackage limits

Tested with the pixi environment:

| Column names | Result |
|--------------|--------|
| `B1` and `b1` | write fails (case-insensitive) |
| `geom` | write fails |
| `fid`, repeated values | write fails |
| `fid`, unique values | the column disappears silently |
| about 2000 columns or more | write fails |

Unsigned integers are widened on reading (`uint16` to `int32`). With 100 000 points and 47 bands: GeoPackage 24 MB, CSV 23 MB, GeoJSON 76 MB.

### 10 km on the demo data

907 points in 9 blocks, the largest with 27 % of them. Of the 11 classes with at least 6 points, 5 are in fewer than 5 blocks, so they cannot be in all 5 test folds.

## Not included

GeoParquet (would avoid the name and column limits, but `pyarrow` is not a declared dependency), block size diagnostics, and the other ideas in `notes.md`.
