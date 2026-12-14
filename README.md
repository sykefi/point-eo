# point-eo

Python library and module for land cover classification with point-based data and large rasters.

Features:

- Sampling features from a raster using point geometries
- Random Forest model training with sklearn
- Model performance metrics
- Prediction on large rasters

See the [demo](docs/demo.md) for more details on features and a guide on running point-eo on the command line.
See the [demo notebook](docs/demo_notebook.ipynb) for a demo of the Python API.

## Quickstart

```bash
# Sample point values from a large raster
# Use an optional domain mask to select a specific area
point-eo sample_raster \
    --points my_points.geojson \
    --input_raster my_raster.tif \
    --target target_column \
    --mask my_mask.tif \
    --out_folder my_folder

# Fit a model and print performance metrics
point-eo analysis \
    --input my_folder/my_raster__my_points__target_column.gpkg \
    --out_prefix my_model \
    --out_folder my_folder

# Outputs the model to a time-stamped RUN_FOLDER under `my_folder`

# Predict for the full raster, with the optional domain mask
point-eo predict --model my_folder/RUN_FOLDER/model.pkl \
    --input_raster my_raster.tif \
    --mask my_mask.tif \
    --out_folder my_folder
```

## Overview

```mermaid
flowchart TD
    pts[/"Points with a class"/]
    ras[/"Raster"/]
    smp["point-eo sample_raster"]
    tab[("GeoPackage: class and band values at each point")]
    ana["point-eo analysis"]
    rep[/"Cross-validation metrics and figures"/]
    mdl[("model.pkl")]
    prd["point-eo predict"]
    prc[/"_C.tif: probability of every class"/]
    prs[/"_S.tif: most probable class"/]
    prm[/"_M.tif: probability of that class"/]
    fsl["point-eo feature_selection"]
    pst["point-eo postprocess_prediction"]
    upd[/"New _S.tif and _M.tif, e.g. with another class table"/]

    pts --> smp
    ras --> smp
    smp --> tab
    tab --> ana
    ana --> rep
    ana --> mdl
    mdl --> prd
    ras --> prd
    prd --> prc
    prd --> prs
    prd --> prm
    tab -.-> fsl
    prc -.-> pst
    pst -.-> upd
```

Dashed arrows are optional steps.

## Installation

`point-eo` needs Python 3.10 or newer and installs with plain `pip`. In a virtual environment:

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install git+https://github.com/sykefi/point-eo
```

(On Linux and macOS, activate with `source .venv/bin/activate`.)

The GDAL Python bindings (`osgeo`) are optional. Only the raster attribute table of the class raster needs them, and `predict` and `postprocess_prediction` skip it without them. To get them, use conda-forge. The easiest way is [pixi](https://pixi.sh), which also gives the development environment:

```cmd
git clone https://github.com/sykefi/point-eo
cd point-eo
pixi install
pixi shell
```

Alternatively, with [miniforge](https://conda-forge.org/download/):

```cmd
conda create -n pointeo python=3.12 -y
conda activate pointeo
conda install gdal -c conda-forge -y

pip install git+https://github.com/sykefi/point-eo
```

Now `point-eo` should be available on the command line. Running

```cmd
point-eo --help
```

shows available commands. You can find documentation of each command by running the command name and `--help`, for example:

```cmd
point-eo analysis --help
```
