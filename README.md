# point-eo

Python library and module for training machine learning models on point-based data and large rasters.

Features:

- Sampling features from a raster using point geometries
- Model training with sklearn
- Model performance metrics
- Prediction on large rasters

See the [demo](docs/demo.md) for more details on features and a guide on running point-eo on the command line. The demo raster is downloaded with `pixi run demo-data` (see [Getting the demo raster](docs/demo.md#getting-the-demo-raster)).
See the [demo notebook](docs/demo_notebook.ipynb) for a demo of the Python API.

## Overview

![Overview](docs/images/point-eo-overview.png)

## Installation

`point-eo` needs Python 3.10 or newer and installs with plain `pip`. In a virtual environment:

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install git+https://github.com/sykefi/point-eo
```

(On Linux and macOS, activate with `source .venv/bin/activate`.)

The GDAL Python bindings (`osgeo`) are optional. Only the raster attribute table of the class raster needs them, and `predict` skips it without them. To get them, use conda-forge. The easiest way is [pixi](https://pixi.sh), which also gives the development environment:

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
