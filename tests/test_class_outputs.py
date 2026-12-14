"""Class codes, confidence and the names stored with them"""

import csv
import importlib.util
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import rasterio as rio
from conftest import CLASSES
from sklearn.ensemble import RandomForestClassifier

from point_eo.inference import predict_array, predict_raster
from point_eo.postprocess import class_entries, postprocess_raster

NAMES = [str(c) for c in CLASSES]


@pytest.fixture(scope="module")
def prediction(tmp_path_factory, model, raster_path):
    out = tmp_path_factory.mktemp("prediction")
    return predict_raster(model, raster_path, out, tile_size=16).outputs


def read(path):
    with rio.open(path) as src:
        return src.read(), src.profile


def attribute_table(path):
    gdal = pytest.importorskip("osgeo.gdal")
    with gdal.ExceptionMgr():
        dataset = gdal.Open(str(path))
        rat = dataset.GetRasterBand(1).GetDefaultRAT()
        if rat is None:
            return None
        return {
            rat.GetValueAsInt(i, 0): rat.GetValueAsString(i, 1)
            for i in range(rat.GetRowCount())
        }


def test_codes_are_numbered_in_sorted_order():
    entries = class_entries(["water", "23", "birch", "9"])

    assert [(e.code, e.name) for e in sorted(entries)] == [
        (1, "9"),
        (2, "23"),
        (3, "birch"),
        (4, "water"),
    ]
    assert [e.name for e in entries] == ["water", "23", "birch", "9"]
    assert len({e.color for e in entries}) == 4


def test_class_table(tmp_path):
    table = tmp_path / "classes.csv"
    table.write_text("code,name,color\n23,birch,#00ff00\n41,water,\n99,unused,\n")

    birch, water = class_entries(["birch", "water"], table)

    assert birch == (23, "birch", (0, 255, 0), "birch")
    assert (water.code, water.name, water.label) == (41, "water", "water")
    with pytest.raises(ValueError, match=r"missing.*spruce"):
        class_entries(["birch", "spruce"], table)


def test_class_table_without_a_label_column_or_colour_in_the_mapping():
    # Tables of models made before `label` existed are (code, colour) pairs
    (entry,) = class_entries(["birch"], {"birch": (7, None)})

    assert (entry.code, entry.name, entry.label) == (7, "birch", "birch")


@pytest.mark.parametrize(
    "content, message",
    [
        ("code;name\n1;water\n", "columns"),
        ("code,name\n1,water\n1,birch\n", "twice"),
        ("code,name\n70000,water\n", "not 0"),
    ],
)
def test_bad_class_table(tmp_path, content, message):
    table = tmp_path / "classes.csv"
    table.write_text(content)

    with pytest.raises(ValueError, match=message):
        class_entries(["water"], table)


def test_class_and_confidence(model, raster_data, valid, prediction):
    proba = predict_array(model, raster_data, valid)

    classes, class_profile = read(prediction["class"])
    confidence, confidence_profile = read(prediction["confidence"])

    assert class_profile["dtype"] == "uint8" and class_profile["nodata"] == 255
    np.testing.assert_array_equal(classes[0][~valid], 255)
    np.testing.assert_array_equal(classes[0][valid], proba[:, valid].argmax(axis=0) + 1)
    assert confidence_profile["nodata"] == 255
    np.testing.assert_array_equal(confidence[0][~valid], 255)
    np.testing.assert_allclose(
        confidence[0][valid] / 254, proba[:, valid].max(axis=0), atol=0.5 / 254
    )


def test_names_are_stored_with_the_classes(prediction):
    expected = {code: name for code, name in enumerate(NAMES, start=1)}
    path = prediction["class"]

    with rio.open(path) as src:
        assert json.loads(src.tags(1)["CLASS_NAMES"]) == {
            str(code): name for code, name in expected.items()
        }
        colormap = src.colormap(1)
    assert len({colormap[code] for code in expected}) == len(expected)
    assert attribute_table(path) == expected

    with (path.parent / "synth_classes.csv").open() as f:
        assert {int(row["code"]): row["name"] for row in csv.DictReader(f)} == expected
    palette = ET.parse(path.with_suffix(".qml")).iter("paletteEntry")
    assert {int(e.get("value")): e.get("label") for e in palette} == expected
    # Nothing is kept in a sidecar that is lost when the file is copied alone
    assert not list(path.parent.glob("*.aux.xml"))


def test_labels_are_shown_instead_of_names(tmp_path, model, raster_path):
    table = tmp_path / "classes.csv"
    table.write_text(
        "code,name,label,color\n"
        f"23,{NAMES[0]},Moors and heathland,#a6ff80\n"
        f'24,{NAMES[1]},"Water, lakes",\n'
        f"25,{NAMES[2]},,\n"
    )

    result = predict_raster(
        model, raster_path, tmp_path / "out", class_table=table, outputs=["class"]
    )

    expected = {23: "Moors and heathland", 24: "Water, lakes", 25: NAMES[2]}
    path = result.outputs["class"]
    with rio.open(path) as src:
        assert json.loads(src.tags(1)["CLASS_NAMES"]) == {
            str(code): label for code, label in expected.items()
        }
    with (path.parent / "synth_classes.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert {int(r["code"]): r["label"] for r in rows} == expected
    assert {int(r["code"]): r["name"] for r in rows} == dict(
        zip(expected, NAMES, strict=True)
    )
    palette = ET.parse(path.with_suffix(".qml")).iter("paletteEntry")
    assert {int(e.get("value")): e.get("label") for e in palette} == expected
    if importlib.util.find_spec("osgeo") is not None:
        assert attribute_table(path) == expected
    # The classes.csv that predict writes works as a class table
    again = predict_raster(
        model,
        raster_path,
        tmp_path / "again",
        class_table=path.parent / "synth_classes.csv",
        outputs=["class"],
    )
    assert read(again.outputs["class"])[0].tolist() == read(path)[0].tolist()


def test_without_gdal_bindings(tmp_path, monkeypatch, model, raster_path):
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "osgeo", None)
        result = predict_raster(model, raster_path, tmp_path, outputs=["class"])

    with rio.open(result.outputs["class"]) as src:
        assert "CLASS_NAMES" in src.tags(1)
    assert attribute_table(result.outputs["class"]) is None


def test_selected_outputs(tmp_path, model, raster_path):
    result = predict_raster(model, raster_path, tmp_path, outputs=["confidence"])

    assert list(result.outputs) == ["confidence"]
    assert [p.name for p in tmp_path.iterdir()] == ["synth_M.tif"]
    with pytest.raises(ValueError, match="outputs"):
        predict_raster(model, raster_path, tmp_path, outputs=["classes"])


def test_large_codes_use_uint16(tmp_path, model, raster_path, valid):
    table = tmp_path / "classes.csv"
    table.write_text("code,name\n111,11\n311,22\n512,33\n")

    result = predict_raster(
        model, raster_path, tmp_path, class_table=table, outputs=["class"]
    )

    with rio.open(result.outputs["class"]) as src:
        assert src.dtypes[0] == "uint16" and src.nodata == 65535
        assert set(np.unique(src.read(1)[valid])) == {111, 311, 512}
        assert 311 in src.colormap(1)


def test_16_bit(tmp_path, model, raster_path, raster_data, valid):
    result = predict_raster(model, raster_path, tmp_path, bit_depth=16)

    data, profile = read(result.outputs["proba"])
    assert profile["dtype"] == "uint16" and profile["nodata"] == 65535
    np.testing.assert_allclose(
        data[:, valid] / 65534,
        predict_array(model, raster_data, valid)[:, valid],
        atol=1 / 65534,
    )


def test_string_class_names(tmp_path, raster_data, raster_path, training_table):
    names = dict(zip(CLASSES, ["spruce", "water", "birch"], strict=True))
    model = RandomForestClassifier(n_estimators=5, random_state=0).fit(
        training_table.iloc[:, 1:].to_numpy(),
        training_table["target"].map(names).to_numpy(),
    )

    result = predict_raster(model, raster_path, tmp_path)

    with rio.open(result.outputs["proba"]) as src:
        assert list(src.descriptions) == ["birch", "spruce", "water"]
    with rio.open(result.outputs["class"]) as src:
        assert json.loads(src.tags(1)["CLASS_NAMES"]) == {
            "1": "birch",
            "2": "spruce",
            "3": "water",
        }


def test_postprocess_matches_predict(tmp_path, prediction):
    result = postprocess_raster(prediction["proba"], tmp_path)

    assert result["class"].name == "synth_S.tif"
    np.testing.assert_array_equal(
        read(result["confidence"])[0], read(prediction["confidence"])[0]
    )
    classes, expected = read(result["class"])[0], read(prediction["class"])[0]
    # Quantised probabilities can tie where the exact ones do not
    assert (classes != expected).mean() < 0.01
    np.testing.assert_array_equal(classes == 255, expected == 255)
    with pytest.raises(FileExistsError):
        postprocess_raster(prediction["proba"], tmp_path)


def test_postprocess_rejects_0_1_rasters(tmp_path, raster_path):
    with pytest.raises(ValueError, match=r"0\.1\.x"):
        postprocess_raster(raster_path, tmp_path)
