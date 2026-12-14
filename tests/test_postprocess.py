import numpy as np
import pytest
import rasterio as rio
from conftest import run_cli, write_raster

from point_eo.postprocess import class_colors

LABELS = ["11", "22", "33"]


@pytest.fixture
def label_map(tmp_path):
    path = tmp_path / "label_map.txt"
    path.write_text("".join(f"{label}\n" for label in LABELS))
    return path


@pytest.fixture
def probabilities(tmp_path):
    """Like the output of predict, without band names. The first row has no
    prediction, in the second the most probable class is the column index"""
    data = np.full((3, 2, 3), 10, dtype="uint8")
    for col in range(3):
        data[col, :, col] = 200
    data[:, 0] = 255
    path = write_raster(tmp_path / "proba_C.tif", data, nodata=255)
    with rio.open(path, "r+") as dst:
        dst.scales = [1 / 254] * 3
    return path


def postprocess(raster, out_folder, *extra):
    run_cli(
        "postprocess_prediction",
        "--input_raster",
        raster,
        "--out_folder",
        out_folder,
        *extra,
    )


def test_class_and_confidence_rasters(tmp_path, probabilities, label_map):
    postprocess(probabilities, tmp_path, "--label_map", label_map)

    with rio.open(tmp_path / "proba_S.tif") as src:
        assert src.nodata == 255
        np.testing.assert_array_equal(src.read(1), [[255, 255, 255], [1, 2, 3]])
    with rio.open(tmp_path / "proba_M.tif") as src:
        assert src.nodata == 255
        np.testing.assert_array_equal(src.read(1), [[255, 255, 255], [200, 200, 200]])
    table = (tmp_path / "proba_classes.csv").read_text().splitlines()
    assert [line.split(",")[1] for line in table[1:]] == LABELS


def test_band_descriptions_are_the_default_names(tmp_path, probabilities, label_map):
    with pytest.raises(ValueError, match="no names"):
        postprocess(probabilities, tmp_path / "unnamed")

    run_cli(
        "set_band_description",
        "--input_raster",
        probabilities,
        "--label_map",
        label_map,
    )
    with rio.open(probabilities) as src:
        assert list(src.descriptions) == LABELS
    postprocess(probabilities, tmp_path / "named")


def test_set_band_description_on_predict_output(tmp_path, model_path, raster_path):
    run_cli(
        "predict",
        "--model",
        model_path,
        "--input_raster",
        raster_path,
        "--out_folder",
        tmp_path,
        "--outputs",
        "proba",
        "--verbose",
        0,
    )
    (output,) = tmp_path.glob("*_C.tif")
    names = tmp_path / "names.txt"
    names.write_text("kuusi\nmänty\nkoivu\n", encoding="utf-8")

    run_cli("set_band_description", "--input_raster", output, "--label_map", names)

    with rio.open(output) as src:
        assert list(src.descriptions) == ["kuusi", "mänty", "koivu"]


@pytest.mark.parametrize("command", ["set_band_description", "postprocess_prediction"])
def test_label_count_must_match_bands(tmp_path, probabilities, command):
    label_map = tmp_path / "short.txt"
    label_map.write_text("11\n22\n")
    extra = ["--out_folder", tmp_path] if command == "postprocess_prediction" else []

    with pytest.raises(ValueError, match="2 labels"):
        run_cli(
            command,
            "--input_raster",
            probabilities,
            "--label_map",
            label_map,
            *extra,
        )


def test_class_colors_are_distinct():
    assert len(set(class_colors(60))) == 60
