# point-eo demo commands for UNIX shells

The commands of [demo.md](demo.md) with `\` line continuations and `/` paths, for bash and zsh. Run them in order from the repository folder, with the environment active (`pixi shell`) or with `pixi run` in front of each `point-eo`.

The run folder of `analysis` and the outputs of `predict` have a time stamp or the run folder's name in them, so the later steps find them with shell variables instead of the fixed names of `demo.md`.

## 00. Demo raster

Downloads `data/s2_2018_lataseno.tif` (needs a network, leaves an existing file alone).

```bash
pixi run demo-data
```

## 01. Sampling data from a raster

```bash
point-eo sample_raster \
    --points data/points_clc.geojson \
    --input_raster data/s2_2018_lataseno.tif \
    --target corine \
    --out_folder test_project/samples
```

With a CSV (and the coordinates `x` and `y`) beside the GeoPackage, and only the target and the bands:

```bash
point-eo sample_raster \
    --points data/points_clc.geojson \
    --input_raster data/s2_2018_lataseno.tif \
    --target corine \
    --minimal \
    --csv \
    --out_folder test_project/samples_csv
```

## 02. Training a Random Forest model

```bash
point-eo analysis \
    --input test_project/samples/s2_2018_lataseno__points_clc__corine.gpkg \
    --out_prefix demo_rf \
    --out_folder test_project/analysis \
    --remove_classes_smaller_than 6 \
    --class_table data/demo_classes.csv \
    --block_size 5000
```

Find the newest run folder for the later steps:

```bash
RUN=$(\ls -d test_project/analysis/demo_rf__* | sort | tail -n 1)
MODEL=$RUN/model.pkl
echo "$MODEL"
```

### From a CSV

A CSV does not say which columns are the target and the features, and has no coordinate system:

```bash
point-eo analysis \
    --input test_project/samples_csv/s2_2018_lataseno__points_clc__corine.csv \
    --target corine \
    --features "B*" \
    --block_size 5000 \
    --out_prefix demo_rf_csv \
    --out_folder test_project/analysis \
    --remove_classes_smaller_than 6
```

### Selected bands

```bash
point-eo analysis \
    --input test_project/samples/s2_2018_lataseno__points_clc__corine.gpkg \
    --features B04,B08,B11 \
    --block_size 5000 \
    --out_prefix demo_rf_3bands \
    --out_folder test_project/analysis \
    --remove_classes_smaller_than 6
```

### Larger fonts in the figures

```bash
point-eo analysis \
    --input test_project/samples/s2_2018_lataseno__points_clc__corine.gpkg \
    --out_prefix demo_rf_fonts \
    --out_folder test_project/analysis \
    --remove_classes_smaller_than 6 \
    --block_size 5000 \
    --confusion_matrix_fonts "22,20,20" \
    --classification_report_fonts "22,20,20"
```

## 02.1 Feature selection (optional)

```bash
point-eo feature_selection \
    --input test_project/samples/s2_2018_lataseno__points_clc__corine.gpkg \
    --out_prefix demo_ \
    --out_folder test_project/feature_selection \
    --remove_classes_smaller_than 6 \
    --block_size 5000 \
    --sequential_feature_selector \
    --n_features_to_select 5 \
    --direction forward
```

## 03. Raster classification

Whole raster:

```bash
point-eo predict \
    --model "$MODEL" \
    --input_raster data/s2_2018_lataseno.tif \
    --out_folder test_project/predictions
```

Only the area of a geometry:

```bash
point-eo predict \
    --model "$MODEL" \
    --input_raster data/s2_2018_lataseno.tif \
    --out_folder test_project/predictions_extent \
    --extent data/demo_extent.shp
```

Only some of the outputs:

```bash
point-eo predict \
    --model "$MODEL" \
    --input_raster data/s2_2018_lataseno.tif \
    --out_folder test_project/predictions_class_confidence \
    --outputs class,confidence
```

## Postprocessing

The name of the probability raster is `<raster>__<run folder>_C.tif`:

```bash
PROB=$(\ls test_project/predictions/*_C.tif | head -n 1)
echo "$PROB"
```

Make the class and confidence rasters again from the probabilities, here with the demo class table:

```bash
point-eo postprocess_prediction \
    --input_raster "$PROB" \
    --out_folder test_project/postprocess \
    --class_table data/demo_classes.csv
```

Rename the bands of the probability raster from the label map. This edits the file in place, so it works on a copy:

```bash
mkdir -p test_project/relabelled
cp "$PROB" test_project/relabelled/
point-eo set_band_description \
    --input_raster "test_project/relabelled/$(basename "$PROB")" \
    --label_map "$RUN/label_map.txt"
```

## Checking the outputs

```bash
ls "$RUN"
ls test_project/predictions test_project/predictions_extent test_project/postprocess
```

Remove everything the demo wrote:

```bash
rm -rf test_project
```
