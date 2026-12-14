"""The commands connected by their files, with default arguments"""

from conftest import BLOCK_ARGS, CLASSES, class_index, pixel_points, run_cli


def test_sample_train_predict(tmp_path, raster_path, sample_pixels):
    targets = [CLASSES[class_index()[p]] for p in sample_pixels]
    points = pixel_points(tmp_path / "points.gpkg", sample_pixels, targets)

    run_cli(
        "sample_raster",
        "--points",
        points,
        "--input_raster",
        raster_path,
        "--target",
        "target",
        "--out_folder",
        tmp_path / "samples",
    )
    (table,) = (tmp_path / "samples").glob("*.gpkg")
    run_cli(
        "analysis",
        "--input",
        table,
        "--out_prefix",
        "rf",
        "--out_folder",
        tmp_path / "models",
        "--n_estimators",
        5,
        *BLOCK_ARGS,
    )
    (run,) = (tmp_path / "models").iterdir()
    run_cli(
        "predict",
        "--model",
        run / "model.pkl",
        "--input_raster",
        raster_path,
        "--out_folder",
        tmp_path / "maps",
        "--verbose",
        0,
    )

    # model.pkl is named after its run folder in the outputs
    name = f"synth__{run.name}"
    assert (tmp_path / "maps" / f"{name}_C.tif").exists()
    assert (tmp_path / "maps" / f"{name}_S.tif").exists()
