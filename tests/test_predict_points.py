"""`predict_points` and `evaluate_predictions`: a model applied to sampled points"""

import geopandas as gpd
import numpy as np
import pytest
from conftest import BANDS, CLASSES, class_index, pixel_points

from point_eo import ModelBundle, evaluate_predictions, predict_array, predict_points
from point_eo.sampling import sample_raster

NAMES = [f"b{i}" for i in range(BANDS)]


@pytest.fixture
def validation(tmp_path, raster_path, sample_pixels):
    """Points on valid pixels with the true class of the stripe as the target"""
    targets = [CLASSES[class_index()[p]] for p in sample_pixels]
    return pixel_points(tmp_path / "validation.gpkg", sample_pixels, targets)


def test_predictions_match_the_raster_prediction(
    validation, raster_path, raster_data, model, sample_pixels
):
    sampled = sample_raster(validation, raster_path, target="target")

    result = predict_points(model, sampled)

    rows, cols = np.array(sample_pixels).T
    expected = predict_array(model, raster_data)[:, rows, cols].T
    proba = result[[f"proba_{c}" for c in model.classes_]].to_numpy()
    assert isinstance(result, gpd.GeoDataFrame)
    assert result.crs == sampled.points.crs
    assert np.allclose(proba, expected)
    assert list(result["predicted"]) == [
        str(c) for c in model.classes_[expected.argmax(1)]
    ]
    assert np.allclose(result["confidence"], expected.max(axis=1))
    assert list(result["target"]) == list(sampled.points["target"])
    assert list(result.geometry) == list(sampled.points.geometry)


def test_a_path_to_a_pickle_is_loaded(validation, raster_path, model, tmp_path):
    sampled = sample_raster(validation, raster_path, target="target")
    path = ModelBundle.from_estimator(model).save(tmp_path / "model.pkl")

    result = predict_points(path, sampled)

    assert list(result["predicted"]) == list(
        predict_points(model, sampled)["predicted"]
    )


def test_features_are_taken_by_name_in_the_order_of_the_model(
    validation, raster_path, model
):
    bundle = ModelBundle.from_estimator(model, feature_names=NAMES)
    sampled = sample_raster(validation, raster_path, target="target", band_names=NAMES)
    expected = predict_points(model, sampled)
    # Same bands in another order, and a band the model does not use
    shuffled = sample_raster(validation, raster_path, target="target", band_names=NAMES)
    shuffled.points = shuffled.points[["geometry", "target", *NAMES[::-1]]]
    shuffled.bands = NAMES[::-1]
    shuffled.points["extra"] = 1.0
    shuffled.bands = [*shuffled.bands, "extra"]

    result = predict_points(bundle, shuffled)

    assert np.allclose(
        result.filter(like="proba_").to_numpy(),
        expected.filter(like="proba_").to_numpy(),
    )


def test_names_that_are_not_columns_are_read_as_predict_reads_them(
    validation, raster_path, model, caplog
):
    """A model without recorded training bands, and points without its names:
    the bands in order, with a warning"""
    bundle = ModelBundle.from_estimator(model, feature_names=NAMES)
    sampled = sample_raster(validation, raster_path, target="target")

    result = predict_points(bundle, sampled)

    assert "does not name its bands" in caplog.text
    assert np.allclose(
        result["confidence"], predict_points(model, sampled)["confidence"]
    )


def test_model_without_names_checks_the_number_of_bands(validation, raster_path, model):
    sampled = sample_raster(validation, raster_path, target="target")
    sampled.points = sampled.points.drop(columns="band3")
    sampled.bands = sampled.bands[:3]

    with pytest.raises(ValueError, match="expects 4 bands"):
        predict_points(model, sampled)


def test_existing_prediction_columns_are_an_error(validation, raster_path, model):
    sampled = sample_raster(validation, raster_path, target="target")
    sampled.points["predicted"] = "x"

    with pytest.raises(ValueError, match=r"already have.*predicted"):
        predict_points(model, sampled)


def test_evaluate_predictions_scores_and_confusion_matrix():
    result = evaluate_predictions(
        [1, 1, 2, 2], ["1", "2", "2", "2"], classes=["1", "2"]
    )

    assert result["n"] == 4
    assert result["classes"] == ["1", "2"]
    assert result["overall"]["accuracy"] == 0.75
    assert result["confusion_matrix"] == [[1, 1], [0, 2]]
    assert result["per_class"]["1"] == {
        "precision": 1.0,
        "recall": 0.5,
        "f1": pytest.approx(2 / 3),
        "support": 2,
    }


def test_evaluate_predictions_keeps_labels_outside_the_classes():
    # "3" is not a class of the model, "2" is never in the true labels
    result = evaluate_predictions(["1", "3"], ["1", "2"], classes=["1", "2"])

    assert result["classes"] == ["1", "2", "3"]
    assert result["per_class"]["2"]["support"] == 0
    assert result["confusion_matrix"] == [[1, 0, 0], [0, 0, 0], [0, 1, 0]]


def test_evaluate_predictions_without_classes_sorts_the_labels():
    result = evaluate_predictions(["b", "a"], ["a", "a"])

    assert result["classes"] == ["a", "b"]


def test_evaluate_predictions_rejects_empty_and_unequal_input():
    with pytest.raises(ValueError, match="No predictions"):
        evaluate_predictions([], [])
    with pytest.raises(ValueError, match="1 values and y_pred 2"):
        evaluate_predictions(["a"], ["a", "b"])


def test_validation_workflow(validation, raster_path, model):
    sampled = sample_raster(validation, raster_path, target="target")

    result = predict_points(model, sampled)
    metrics = evaluate_predictions(
        result["target"], result["predicted"], [str(c) for c in model.classes_]
    )

    assert metrics["n"] == len(sampled.points)
    assert metrics["overall"]["accuracy"] > 0.5
