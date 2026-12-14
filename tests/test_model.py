"""The model bundle: what `analysis` saves and `predict` checks"""

import logging
import pickle

import numpy as np
import pytest
import rasterio as rio
from conftest import BANDS, CLASSES, CSV_ARGS, run_cli, write_raster

from point_eo import model as model_module
from point_eo.inference import predict_array, predict_raster
from point_eo.model import ModelBundle, load_model, model_name

NAMES = [str(c) for c in CLASSES]


@pytest.fixture
def bundle(model):
    return ModelBundle.from_estimator(
        model, feature_names=[f"B{i}" for i in range(BANDS)]
    )


def train(tmp_path, training_table, *extra):
    csv = tmp_path / "table.csv"
    training_table.to_csv(csv, index=False)
    run_cli(
        "analysis",
        "--input",
        csv,
        "--out_prefix",
        "run",
        "--out_folder",
        tmp_path / "out",
        "--n_estimators",
        10,
        *CSV_ARGS,
        *extra,
    )
    (folder,) = (tmp_path / "out").iterdir()
    return folder / "model.pkl"


def test_analysis_saves_a_bundle(tmp_path, training_table):
    path = train(tmp_path, training_table, "--random_seed", 1)

    bundle, _ = load_model(path)

    assert bundle.classes == NAMES
    assert bundle.feature_names == [f"band{i}" for i in range(BANDS)]
    assert bundle.class_table is None
    assert set(bundle.versions) == {"point-eo", "scikit-learn", "numpy"}
    assert bundle.metadata["input"].endswith("table.csv")
    assert bundle.metadata["options"]["random_seed"] == 1
    assert 0 <= bundle.metadata["overall"]["accuracy"] <= 1
    assert sum(bundle.metadata["samples"].values()) == len(training_table)


def test_bare_estimator_is_wrapped(tmp_path, model, model_path):
    from_path, _ = load_model(model_path)
    from_object, _ = load_model(model)

    for bundle in (from_path, from_object):
        assert bundle.classes == NAMES
        assert bundle.feature_names is None
        assert bundle.n_features == BANDS


def test_hash_follows_the_file(tmp_path, bundle):
    first = bundle.save(tmp_path / "a.pkl")
    same = tmp_path / "b.pkl"
    same.write_bytes(first.read_bytes())

    assert load_model(first)[1] == load_model(same)[1]
    assert load_model(first)[1] != load_model(bundle.estimator)[1]


def test_class_table_is_stored_and_used(tmp_path, training_table, raster_path):
    table = tmp_path / "classes.csv"
    table.write_text("code,name,color\n50,11,#ff0000\n60,22,\n70,33,\n")
    path = train(tmp_path, training_table, "--class_table", table)

    stored = load_model(path)[0].class_table
    assert stored["11"] == (50, "#ff0000", None)

    result = predict_raster(path, raster_path, tmp_path / "pred", outputs=["class"])
    with rio.open(result.outputs["class"]) as src:
        assert set(np.unique(src.read(1))) - {src.nodata} <= {50, 60, 70}

    # predict --class_table overrides the model's table
    other = tmp_path / "other.csv"
    other.write_text("code,name\n1,11\n2,22\n3,33\n")
    result = predict_raster(
        path, raster_path, tmp_path / "pred2", outputs=["class"], class_table=other
    )
    with rio.open(result.outputs["class"]) as src:
        assert set(np.unique(src.read(1))) - {src.nodata} <= {1, 2, 3}


def test_class_table_missing_a_class_stops_before_training(tmp_path, training_table):
    table = tmp_path / "classes.csv"
    table.write_text("code,name\n1,11\n2,22\n")

    with pytest.raises(ValueError, match="missing from the class table"):
        train(tmp_path, training_table, "--class_table", table)

    assert not (tmp_path / "out").exists() or not list(
        (tmp_path / "out").glob("*/model.pkl")
    )


def test_wrong_band_count_names_the_model(tmp_path, bundle):
    raster = write_raster(
        tmp_path / "r.tif", np.ones((BANDS + 1, 8, 8), dtype="uint16")
    )

    with pytest.raises(ValueError, match=f"expects {BANDS} bands"):
        predict_raster(bundle, raster, tmp_path / "out")


def test_differing_band_descriptions_warn(tmp_path, bundle, raster_data, caplog):
    raster = write_raster(tmp_path / "r.tif", raster_data)
    with rio.open(raster, "r+") as dst:
        dst.descriptions = ["B3", "B1", "B2", "other"]

    with caplog.at_level(logging.WARNING):
        predict_raster(bundle, raster, tmp_path / "out", outputs=["class"])

    assert "band descriptions" in caplog.text
    assert "band 1: 'B3' in the raster, 'B0' in the model" in caplog.text
    # not all names are found, so the bands are used in order
    assert "reads the bands" not in caplog.text


def test_matching_or_missing_descriptions_do_not_warn(
    tmp_path, bundle, model, raster_data, raster_path, caplog
):
    described = write_raster(tmp_path / "r.tif", raster_data)
    with rio.open(described, "r+") as dst:
        dst.descriptions = bundle.feature_names

    with caplog.at_level(logging.WARNING):
        predict_raster(bundle, described, tmp_path / "a", outputs=["class"])
        # no descriptions in the raster
        predict_raster(bundle, raster_path, tmp_path / "b", outputs=["class"])
        # default names are not compared with descriptions
        default = ModelBundle.from_estimator(
            model, feature_names=[f"band{i}" for i in range(BANDS)]
        )
        predict_raster(default, described, tmp_path / "c", outputs=["class"])

    assert "band descriptions" not in caplog.text


def test_version_mismatch_warns(tmp_path, bundle, caplog):
    bundle.versions["scikit-learn"] = "0.0.1"
    path = bundle.save(tmp_path / "m.pkl")

    with caplog.at_level(logging.WARNING):
        load_model(path)

    assert "scikit-learn 0.0.1" in caplog.text


def test_newer_format_is_refused(tmp_path, bundle):
    bundle.format = model_module.FORMAT + 1
    path = bundle.save(tmp_path / "m.pkl")

    with pytest.raises(ValueError, match="Upgrade point-eo"):
        load_model(path)


def test_unreadable_model(tmp_path):
    path = tmp_path / "m.pkl"
    path.write_bytes(b"not a pickle")

    with pytest.raises(ValueError, match="Cannot load"):
        load_model(path)


def test_not_a_classifier(tmp_path):
    path = tmp_path / "m.pkl"
    path.write_bytes(pickle.dumps({"a": 1}))

    with pytest.raises(ValueError, match="not fitted"):
        load_model(path)


def test_unfitted_classifier():
    from sklearn.ensemble import RandomForestClassifier

    with pytest.raises(ValueError, match="not fitted"):
        ModelBundle.from_estimator(RandomForestClassifier())


def test_inconsistent_bundle(model):
    with pytest.raises(ValueError, match="differ from those of the estimator"):
        ModelBundle(model, classes=["a", "b", "c"])
    with pytest.raises(ValueError, match="feature names"):
        ModelBundle.from_estimator(model, feature_names=["only one"])
    with pytest.raises(ValueError, match="missing from the class table"):
        ModelBundle.from_estimator(model, class_table={"11": (1, None)})


def test_predict_array_takes_a_bundle(bundle, model, raster_data, valid):
    np.testing.assert_array_equal(
        predict_array(bundle, raster_data, valid),
        predict_array(model, raster_data, valid),
    )


def test_model_name():
    assert model_name("/runs/my_run/model.pkl") == "my_run"
    assert model_name("/runs/other.pkl") == "other"
