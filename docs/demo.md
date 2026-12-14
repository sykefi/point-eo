
# point-eo demo


To install the environment and the package, follow the installation instructions in the [README](../README.md) and activate the environment, for example with pixi:

```
pixi shell
```

The commands in this demo are written for the Anaconda Prompt (CMD) on Windows, with `^` at the end of a line to continue the command on the next line. In PowerShell the continuation character is a backtick (`` ` ``), and in UNIX shells a backslash (`` \ ``). Path separators are `\` on Windows and `/` elsewhere (Windows accepts `/` too).

In this demo, we use the data in the [data](../data/) directory (the raster is downloaded first, see below). It consists of georeferenced points `points_clc.geojson` that have a single value `corine`: the value of the [Finnish CORINE Land Cover 2018 20 m raster](https://ckan.ymparisto.fi/en/dataset/corine-maanpeite-2018) (Syke, CC BY 4.0) at the point. These are the raster's own codes (1-49, with Finnish subclasses), not the 3-digit CLC codes: for example `23` is broad-leaved forest on mineral soil, `32` moors and heathland, `43` peatbogs and `48` lakes. The value could be any class from any source, for example field measurements etc.

The raster `s2_2018_lataseno.tif` is a geotiff with 9 bands (B02–B08, B11, B12) from the Sentinel-2 summer 2018 mosaic by [Syke](https://paituli.csc.fi) (CC BY 4.0, contains modified Copernicus Sentinel data). It has the same coordinate system as the points, `EPSG:3067`, and declares 0 as nodata (no pixel of the demo area has it). The raster (44 MB) is not stored in the repository: it is downloaded from the service, only the window of the demo area, by [`data/make_demo_raster.py`](../data/make_demo_raster.py).

### Getting the demo raster

Run this once in the repository folder, with the environment activated and a network connection:

```cmd
pixi run demo-data
```

or `python data/make_demo_raster.py` in any environment with `point-eo` installed. It writes `data/s2_2018_lataseno.tif`, leaves an existing file alone, and replaces it with `--overwrite`. `pixi run test` runs it before the tests, and the tests that use the raster are skipped when it is missing.

![Source data](../docs/images/01_source_data.png)

## Data requirements

- **Points** (`sample_raster --points`): any format and CRS that GeoPandas reads, with a column for the class (or other target). They are reprojected to the CRS of the raster. The class labels are always treated as text, also when they are numbers, so `1, 10, 2` sort as text in reports.
- **Raster**: `sample_raster` samples all bands. Give the bands descriptions: they become the column names, and `predict` finds the bands of the model by them. `sample_raster --band_names` lets you name the columns; without it, a file with no descriptions gives the names `band0`, `band1` and so on. A raster given to `predict` needs the bands that the model uses, see [Which bands the model reads](#which-bands-the-model-reads).
- **CRS**: `sample_raster` needs a raster with a CRS. `predict` also reads one without. `--assign_crs` then sets the CRS of the outputs (the input file is not changed), which `--extent` needs; without it, `predict` warns and the outputs have no CRS either.
- **Nodata**: a pixel is nodata when *any* of its bands is, because a classifier needs a measurement in every band. Points on such pixels and outside the raster are left out of the table, and `predict` writes nodata there. `predict` looks only at the bands that the model uses. `--dropna all` in both commands changes this to *all* bands, and the nodata values of the other bands are then used as if they were measurements. Use the same `--dropna` when training and predicting. The raster should declare its nodata value; if it does not (a warning says so), `--nodata VALUE` gives it, in both commands.
- **Points in the same pixel** are one observation, not several. Points with the same target are reduced to the first of them. If their targets differ, `sample_raster` stops and lists them; `--duplicates first` keeps the first point, `--duplicates drop_conflicts` drops all of them, and `--duplicates keep` skips the check.
- **Mask** (optional): a one band raster on the same grid as the input (same size and pixel origin), 1 where points are kept and pixels classified. `sample_raster --mask` drops points where it is 0 or nodata, and `predict --mask` classifies only the pixels where it is not 0, and does not read the tiles that have none. Use the same mask in both, so that the model is trained where it is used. A mask on another grid is an error.
- **Training table**: the GeoPackage that `sample_raster` writes, which records which column is the target and which are the bands. A CSV works too, with `--target` and `--features` (and `--separator` and `--decimal` if it is not comma separated with a decimal point).


## 01. Sampling data from a raster:


The `sample_raster` command samples points from a raster, saving a chosen value (here `corine`, the Corine land cover class) and the raster values in that point to a table.

```cmd
point-eo sample_raster ^
    --points data\points_clc.geojson ^
    --input_raster data\s2_2018_lataseno.tif ^
    --target corine ^
    --out_folder test_project\samples
```

This writes a [GeoPackage](https://www.geopackage.org/) `s2_2018_lataseno__points_clc__corine.gpkg` to the `--out_folder`. It has a point for every kept input point, in the coordinate system of the raster, with all attributes of the input points and a column for every band:

| id | corine | B02 | B03 | ... |
|----|--------|-----|-----|-----|
| 0  | 34     | 236 | 426 | ... |
| 2  | 43     | 369 | 640 | ... |

The band columns are named by the band descriptions of the raster, or `band0`, `band1`, ... if the raster has none or two are the same. The GeoPackage also records which column is the target and which are the bands, which `analysis` reads. A GeoPackage opens directly in QGIS. Saving it again in another program can lose that record; `analysis` then asks for `--target` and `--features`.

The points can be in any coordinate system; they are reprojected to that of the raster. Points outside the raster, on nodata (see above) or in a pixel that another point already covers are left out, and their number is printed.

If you want other names for the bands, pass a `.txt` file to the `--band_names` argument. The file should have each band name on its own row, one for every band of the raster, for example for two bands:

```
height
NDVI
```

Other options:

- `--minimal` writes only the target and the bands, not the other attributes of the points.
- `--csv` also writes a CSV with the same columns and the coordinates `x` and `y`.
- `--shp` also writes a Shapefile, which cuts column names to 10 characters.

A GeoPackage has some limits on column names: they ignore case (`B1` and `b1` are the same), `geom` cannot be used and about 2000 columns is the most. A column `fid` of the points is renamed to `fid_original`, and a band with the name of an attribute is an error.

See `point-eo sample_raster --help` for all parameters.

## 02. Training a Random Forest model for the sampled points

The `analysis` -command fits a Random Forest to the data, and evaluates the model with cross-validation.

```cmd
point-eo analysis ^
    --input test_project\samples\s2_2018_lataseno__points_clc__corine.gpkg ^
    --out_prefix demo_rf ^
    --out_folder test_project\analysis ^
    --remove_classes_smaller_than 6 ^
    --class_table data\demo_classes.csv ^
    --block_size 5000
```

`data\demo_classes.csv` gives the classes their Corine names and colours in the class raster (see [Class codes](#class-codes)). `--block_size` is explained in [Cross-validation by location](#cross-validation-by-location).

### Target and features

For a GeoPackage written by `sample_raster`, the target is the `--target` of `sample_raster` and the features are the bands. Other columns of the table are not used. To choose yourself:

- `--target class` names another target.
- `--features B04,B08,B11` uses only these columns, in this order. A name can be a pattern (`*`, `?` and `[...]`), such as `--features "B0*"`, which matches the columns in the order of the table. Use double quotes: the Windows command prompt keeps single quotes.
- `--features_file features.txt` reads the names or patterns from a file, one per line, instead of `--features`.

A CSV does not say which columns are what, so it needs both `--target` and `--features`, and for tables that are not comma separated with a decimal point also `--separator` and `--decimal`, for example `--separator ";" --decimal ","`. A CSV also has no coordinate system, so see below for the blocks.

A feature that is not a band of the sampled raster (an attribute of the points, such as a height) can be used, but then `analysis` warns that the model cannot classify rasters: `predict` refuses it, unless `--bands` gives a raster band for every feature.

### Cross-validation by location

Training points that are close to each other are alike. With random folds, neighbours end up in both the training and the test fold, and the accuracy looks too good. `analysis` therefore splits the data by location:

- `--cv spatial_blocks` (default) puts the points of each square block in the same fold. The side of the block is `--block_size`, in the units of the coordinate system of the raster (metres for a geographic one, whose points are projected to UTM for the blocks). The default is 10 km. For a CSV the coordinates are the columns `x` and `y` (change the names with `--x_column` and `--y_column`), and `--block_size` is required.
- `--cv group --group_column plot` keeps all the rows with the same value in the column `plot` in the same fold.
- `--cv random` uses random stratified folds.

The block size and the number of blocks with points are printed. The demo area is small: 10 km gives only 9 blocks there, so the demo uses 5000 m. A class whose points are in fewer blocks than there are folds cannot be in every test fold, and `analysis` warns about it. `analysis` stops if there are fewer blocks than folds. The columns used for the split are not features. `feature_selection` has the same options.

Each run gets its own folder, `<out_folder>\<out_prefix>__<table>__<time>`:

| File | Content |
|------|---------|
| `model.pkl` | The model bundle: the classifier fitted on all the data, with its class names, feature names, class table, library versions and the table, options and scores of the run. Used by `predict` |
| `label_map.txt` | The class names in the order of the model |
| `metrics.json` | Scores over all folds and for each fold, scores per class (precision, recall, F1, and for each class against the rest `prevalence`, `average_precision` and `roc_auc` from the probabilities), the confusion matrix, and the options of the run |
| `metrics.png` | Scores and number of samples per class |
| `confusion.png` | Confusion matrix |
| `permutation_importance.png` | Importance of the features (`.csv` with `--save_permutation_importance`) |
| `predictions.csv` | Every tested sample: `y_true`, `y_pred`, the probability of every class (`proba_<class>`), the `fold`, the `row` of the training table, and the columns used for the split (such as `x` and `y`, the coordinates in the coordinate system of the raster). Use the probabilities for precision-recall curves and thresholds |
| `run.log` | What was printed to the command line |

The scores are also printed, with their standard deviation over the folds. Permutation importance tells how important the different channels are to the final classification.

The fonts of the output graphs can be changed with the parameters

```cmd
--confusion_matrix_fonts "22,20,20"
--classification_report_fonts "22,20,20"
```

A `.pkl` file runs code when it is loaded, so only use models you trust.

`predict` checks the bundle against the raster (see [Which bands the model reads](#which-bands-the-model-reads)) and warns if scikit-learn or numpy differ from the versions that made the model. To fix the codes and colours of the class raster in the model, give `analysis --class_table my_classes.csv` (see [Class codes](#class-codes)); `predict --class_table` overrides it.

If your dataset has a lot of classes, the probability raster can be very large, as it has as many channels as your training data has classes. You can reduce the number of classes by removing classes that have less than X samples with the parameter `--remove_classes_smaller_than X`.

With our test dataset the graphs look like this:

![Classification](../docs/images/02_classification.png)
![Confusion matrix](../docs/images/03_confusion.png)
![Permutation](../docs/images/04_permutation.png)

See `point-eo analysis --help` for all parameters.

## 02.1 Feature selection (optional)

The `analysis` command reports the permutation importance of every feature. The `feature_selection` command also offers Sequential Feature Selection, which uses the `SequentialFeatureSelector` class of `sklearn` for forward or backward selection. The results are printed and saved to a log file. The permutation importance is computed on held-out cross-validation folds.

Neighbouring spectral bands are strongly correlated. A band can then get a low permutation importance because the model finds the same information in another band, and the selected set of features can change between runs.

```cmd
point-eo feature_selection ^
    --input test_project\samples\s2_2018_lataseno__points_clc__corine.gpkg ^
    --out_prefix demo_ ^
    --out_folder test_project\feature_selection ^
    --remove_classes_smaller_than 6 ^
    --block_size 5000 ^
    --sequential_feature_selector ^
    --n_features_to_select 5 ^
    --direction forward
```

## 03. Raster classification

Classifying the entire raster is done with the `predict` command

```cmd
point-eo predict ^
    --model test_project\analysis\demo_rf__s2_2018_lataseno__points_clc__corine__2023-10-13T10-51-44\model.pkl ^
    --input_raster data\s2_2018_lataseno.tif ^
    --out_folder test_project\predictions
```

If you only need part of the raster, pass a geometry file to the `--extent` parameter. Only the pixels inside the geometry are classified, and the outputs are cropped to its bounds. `--mask mask.tif` limits the classification to the pixels where a mask raster on the grid of the input is not 0; with a mask that covers a small part of a large raster this is also much faster, because the tiles without mask pixels are not read. Both can be given.

```cmd
point-eo predict ^
    --model test_project\analysis\demo_rf__s2_2018_lataseno__points_clc__corine__2023-10-13T10-51-44\model.pkl ^
    --input_raster data\s2_2018_lataseno.tif ^
    --out_folder test_project\predictions_extent ^
    --extent data\demo_extent.shp
```

## Which bands the model reads

A model made from a `sample_raster` GeoPackage remembers the band number of every feature, and the band descriptions of the training raster. `predict` reads only those bands, in the order of the features, and finds them again if the raster is laid out differently:

| The raster to predict | Bands read |
|---|---|
| Has the training descriptions at the training band numbers | The training band numbers |
| Has the description of every needed band exactly once, at other positions | The bands with those descriptions, printed to the log. The order can differ, and the raster can have more bands or only the needed ones |
| Has no band descriptions | The training band numbers, with a warning that they cannot be checked |
| Has other descriptions, none of a needed band at another position (for example another year, with the dates in the names) | The training band numbers, with a warning: check that the raster has the same layout |
| Has some needed descriptions at other positions, but not all can be found | None: `predict` stops with an error |

The descriptions compared are those of the raster, so names given with `sample_raster --band_names` do not matter here. Programs do not all keep descriptions: `gdal_merge.py -separate` drops them. Names such as `Layer_1`, `Layer_2`, which Erdas Imagine gives to unnamed bands, say nothing about the content, so a different order of such bands cannot be detected.

To choose the bands yourself, give their numbers in the order of the features of the model (the order printed by `analysis`, and `features` in `metrics.json`):

```
--bands 8,7,3
```

A model trained from a CSV does not know the training raster. It finds the bands by matching the feature names to the band descriptions, or from the names `band0`, `band1`, .... Failing that, the raster must have exactly as many bands as the model has features, in the same order. `--bands` works with these models too.

## Outputs

The outputs are Cloud Optimized GeoTIFFs in the grid and CRS of the input, named `<raster>__<model>` followed by one of the endings below. For a `model.pkl` made by `analysis`, `<model>` is the name of its run folder.

| File | Content |
|------|---------|
| `_C.tif` | Class probabilities, one band per class, named after the class |
| `_S.tif` | The most probable class |
| `_M.tif` | The probability of that class |
| `_classes.csv` | Code, name, label and colour of every class in `_S.tif` |
| `_S.qml` | QGIS style, loaded automatically with `_S.tif` |

Choose some of the rasters with `--outputs`, for example `--outputs class,confidence`. The probability raster has as many bands as there are classes, so it is by far the largest.

Probabilities and confidence are stored as integers from 0 to 254, with 255 as nodata. The files declare the scale (1/254), so tools that apply it show values from 0 to 1. With `--bit_depth 16` the range is 0 to 65534 and nodata is 65535.

A pixel is nodata when any of the bands that the model reads is, or with `--dropna all` when all of them are. If the raster does not declare its nodata value, give it with `--nodata`. Use the same `--dropna` as in `sample_raster`.

## Class codes

A pixel of `_S.tif` holds a number. By default the classes of the model are numbered from 1, names that are numbers in numeric order and before the others, so without a class table `1` is class `23` in the demo. The names are stored in the file and in `_classes.csv`.

To choose the numbers, names and colours yourself, and to keep them the same between models, give a comma separated file with `--class_table`, either to `analysis` (it is stored in the model) or to `predict` (it overrides the model's). The columns are:

- `code`: the value of the class in `_S.tif`, 0 to 65534
- `name`: the class label of your training data, which the model knows the class by
- `label`: the name shown in `_S.tif`, `_classes.csv` and the QGIS style. Optional, the default is `name`
- `color`: `#rrggbb`. Optional, the default is a palette

The demo table, `data/demo_classes.csv`, keeps the Corine values as codes and shows the official English names of the [Finnish Corine 2018 raster](https://ckan.ymparisto.fi/en/dataset/corine-maanpeite-2018) (the colours are our choice):

```
code,name,label,color
23,23,Broad-leaved forest on mineral soil,#80ff00
25,25,Coniferous forest on mineral soil,#00a600
```

Every class of the model must be in the table, and the `_classes.csv` that `predict` writes can be used as a table.

## Large rasters

The raster is processed in tiles, several at a time. `--workers` sets how many (default: the number of CPUs) and `--memory_mb` limits the memory they use together (default: 4096). The model itself needs memory in addition to this.

If a run is interrupted, run the same command again: finished tiles are kept in a `_tiles` folder in `--out_folder` and are not computed again. `--overwrite` starts from the beginning and replaces existing outputs.

See `point-eo predict --help` for all parameters.

The probabilities are the (uncalibrated) class probabilities of the classifier. For example, the band for class 23 (broad-leaved forest on mineral soil) looks like this:

![clc_23](../docs/images/05_classification_out.png)

and class 32 (moors and heathland) looks like this:

![clc_32](../docs/images/05_32_moors_and_heathland.png)

## Postprocessing

`predict` already writes the class and confidence rasters. To make them again from a probability raster, for example with another class table, use

```cmd
point-eo postprocess_prediction ^
    --input_raster test_project\predictions\s2_2018_lataseno__demo_rf__s2_2018_lataseno__points_clc__corine__2023-10-13T10-51-44_C.tif ^
    --out_folder test_project\postprocess ^
    --class_table my_classes.csv
```

The class names are taken from the band names of the input. The bands can be renamed from a label map, one name per line, with

```cmd
point-eo set_band_description ^
    --input_raster test_project\predictions\s2_2018_lataseno__demo_rf__s2_2018_lataseno__points_clc__corine__2023-10-13T10-51-44_C.tif ^
    --label_map test_project\analysis\demo_rf__s2_2018_lataseno__points_clc__corine__2023-10-13T10-51-44\label_map.txt
```

Final classification with paletted values corresponding to the most probable class:

![final_S](../docs/images/06_final_S.png)

With quality source rasters and a well-curated class taxonomy, Random Forest classifiers can perform very well. 