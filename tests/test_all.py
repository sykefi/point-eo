"""Smoke tests of the commands on the demo data"""

import pickle
from pathlib import Path

import pytest

from point_eo import inference, tables, training
from point_eo.cli import (
    analysis,
    feature_selection,
    postprocess_prediction,
    predict,
    sample_raster,
    set_band_description,
)
from point_eo.cli import build_parser as get_parser
from point_eo.sampling import sample_raster as sample

ROOT = Path(__file__).parent.parent
DEMO_RASTER = str(ROOT / "data/s2_2018_lataseno.tif")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not Path(DEMO_RASTER).exists(),
        reason=(
            "no demo raster: run `pixi run demo-data` "
            "(or python data/make_demo_raster.py)"
        ),
    ),
]


@pytest.fixture(autouse=True)
def run_in_tmp_path(tmp_path, monkeypatch):
    """Outputs (relative paths) and temporary files end up in tmp_path"""
    monkeypatch.chdir(tmp_path)


@pytest.fixture(scope="module")
def table_path(tmp_path_factory):
    """The GeoPackage that sample_raster writes for the demo points"""
    path = tmp_path_factory.mktemp("samples") / "demo.gpkg"
    sampled = sample(ROOT / "data/points_clc.geojson", DEMO_RASTER, target="corine")
    return str(sampled.save(path))


@pytest.fixture(scope="module")
def rf_model(tmp_path_factory, table_path):
    """Random forest trained on the demo table, as `analysis` would"""
    table, _ = tables.drop_small_classes(tables.read_table(table_path), 6)
    model = training.build_random_forest(random_state=0)
    model.fit(table.features.to_numpy(), table.target.to_numpy())
    path = tmp_path_factory.mktemp("demo_model") / "demo_rf_model.pkl"
    path.write_bytes(pickle.dumps(model))
    return str(path)


@pytest.fixture
def demo_prediction(tmp_path, rf_model):
    """Probability raster of the demo data"""
    result = inference.predict_raster(
        rf_model, DEMO_RASTER, tmp_path / "demo", outputs=["proba"]
    )
    return str(result.outputs["proba"])


@pytest.fixture
def demo_label_map(tmp_path):
    path = tmp_path / "label_map.txt"
    path.write_text(
        "".join(f"{c}\n" for c in [23, 24, 25, 28, 32, 33, 34, 35, 43, 47, 48])
    )
    return str(path)


def test_sample_raster():
    test_args = [
        "sample_raster",
        "--points",
        str(ROOT / "data/points_clc.geojson"),
        "--input_raster",
        DEMO_RASTER,
        "--target",
        "corine",
        "--out_folder",
        "test_project/samples",
    ]
    parser = get_parser()
    args = parser.parse_args(test_args)
    sample_raster.main(args)


def test_analysis(table_path):
    test_args = [
        "analysis",
        "--input",
        table_path,
        "--out_prefix",
        "demo_rf",
        "--out_folder",
        "test_project/analysis",
        "--remove_classes_smaller_than",
        "6",
    ]
    parser = get_parser()
    args = parser.parse_args(test_args)
    analysis.main(args)


def test_analysis_save_permutation_importance(table_path):
    test_args = [
        "analysis",
        "--input",
        table_path,
        "--out_prefix",
        "demo_rf",
        "--save_permutation_importance",
        "--out_folder",
        "test_project/analysis",
        "--remove_classes_smaller_than",
        "6",
    ]
    parser = get_parser()
    args = parser.parse_args(test_args)
    analysis.main(args)


def test_feature_selection(table_path):
    test_args = [
        "feature_selection",
        "--input",
        table_path,
        "--out_prefix",
        "demo_rf",
        "--out_folder",
        "test_project/feature_selection",
        "--remove_classes_smaller_than",
        "6",
        "--sequential_feature_selector",
        "--n_features_to_select",
        "5",
        "--direction",
        "forward",
    ]
    parser = get_parser()
    args = parser.parse_args(test_args)
    feature_selection.main(args)


def test_predict_extent(rf_model):
    test_args = [
        "predict",
        "--model",
        rf_model,
        "--input_raster",
        DEMO_RASTER,
        "--extent",
        str(ROOT / "data/demo_extent.shp"),
        "--out_folder",
        "test_project/predictions_extent",
    ]
    parser = get_parser()
    args = parser.parse_args(test_args)
    predict.main(args)


def test_predict_whole_raster(rf_model):
    test_args = [
        "predict",
        "--model",
        rf_model,
        "--input_raster",
        DEMO_RASTER,
        "--out_folder",
        "test_project/predictions",
    ]
    parser = get_parser()
    args = parser.parse_args(test_args)
    predict.main(args)


def test_predict_try_overwrite(rf_model):
    stem = f"s2_2018_lataseno__{Path(rf_model).stem}"
    dir = Path(f"test_project/predictions_overwrite/{stem}_tiles")
    dir.mkdir(parents=True, exist_ok=True)
    Path(dir, "demo.tif").touch()
    test_args = [
        "predict",
        "--model",
        rf_model,
        "--input_raster",
        DEMO_RASTER,
        "--out_folder",
        "test_project/predictions_overwrite",
    ]
    parser = get_parser()
    args = parser.parse_args(test_args)
    with pytest.raises(FileExistsError):
        predict.main(args)


def test_set_band_description(demo_prediction, demo_label_map):
    test_args = [
        "set_band_description",
        "--input_raster",
        demo_prediction,
        "--label_map",
        demo_label_map,
    ]
    parser = get_parser()
    args = parser.parse_args(test_args)
    set_band_description.main(args)


def test_postprocess_prediction(demo_prediction, demo_label_map):
    test_args = [
        "postprocess_prediction",
        "--input_raster",
        demo_prediction,
        "--out_folder",
        "test_project/predictions",
        "--label_map",
        demo_label_map,
    ]
    parser = get_parser()
    args = parser.parse_args(test_args)
    postprocess_prediction.main(args)
