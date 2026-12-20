import csv

import numpy as np
import pytest

from data.pipeline import DatasetPipeline


def make_csv(tmp_path):
    path = tmp_path / "pipeline_data.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["hours", "practice", "marks"])
        writer.writerows([
            [1, 2, 30],
            [2, 3, 40],
            [3, "", 50],
            [4, 5, 60],
            [5, 6, 70],
            [6, 7, 80],
            [7, 8, 90],
            [8, 9, 95],
            [9, 10, 98],
            [10, 11, 99],
        ])
    return path


def test_pipeline_returns_arrays_datasets_and_loaders(tmp_path):
    pipeline = DatasetPipeline(
        make_csv(tmp_path), "marks", test_size=0.2, batch_size=4
    )
    result = pipeline.prepare()

    assert result["X_train"].shape == (8, 2)
    assert result["X_test"].shape == (2, 2)
    assert len(result["train_dataset"]) == 8
    assert len(result["test_dataset"]) == 2
    assert result["feature_names"] == ["hours", "practice"]
    assert result["summary"]["missing_values_after_imputation"] == 0


def test_pipeline_loader_batch_shapes(tmp_path):
    result = DatasetPipeline(
        make_csv(tmp_path), "marks", batch_size=4
    ).prepare()

    features, targets = next(iter(result["train_loader"]))
    assert features.shape == (4, 2)
    assert targets.shape == (4, 1)


def test_pipeline_is_reproducible_for_split(tmp_path):
    path = make_csv(tmp_path)
    first = DatasetPipeline(path, "marks", random_state=17).prepare()
    second = DatasetPipeline(path, "marks", random_state=17).prepare()

    assert np.array_equal(first["X_train"], second["X_train"])
    assert np.array_equal(first["y_test"], second["y_test"])


def test_pipeline_fits_preprocessing_on_training_data_only(tmp_path):
    path = tmp_path / "leakage.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["feature", "target"])
        writer.writerows([[1, 10], [2, 20], [3, 30], [4, 40], [10000, 50]])

    pipeline = DatasetPipeline(
        path, "target", test_size=0.2, random_state=0,
        scaling_method="standard",
    )
    result = pipeline.prepare()

    expected_mean = np.mean(
        # Recreate the exact deterministic training rows using the existing splitter.
        __import__("preprocessing.dataset_split", fromlist=["split_dataset"])
        .split_dataset(np.array([[1.], [2.], [3.], [4.], [10000.]]),
                       np.array([10., 20., 30., 40., 50.]),
                       test_size=0.2, random_state=0)[0],
        axis=0,
    )
    assert np.allclose(pipeline.scaler_.parameters_[0], expected_mean)
    assert result["summary"]["missing_values_after_imputation"] == 0


def test_get_loaders_requires_prepare(tmp_path):
    pipeline = DatasetPipeline(make_csv(tmp_path), "marks")
    with pytest.raises(RuntimeError):
        pipeline.get_loaders()


def test_get_loaders_returns_both_loaders(tmp_path):
    pipeline = DatasetPipeline(make_csv(tmp_path), "marks")
    pipeline.prepare()
    train_loader, test_loader = pipeline.get_loaders()
    assert len(train_loader.dataset) == 8
    assert len(test_loader.dataset) == 2


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True])
def test_invalid_batch_size_rejected(tmp_path, batch_size):
    with pytest.raises(ValueError):
        DatasetPipeline(make_csv(tmp_path), "marks", batch_size=batch_size)


def test_missing_target_column_rejected(tmp_path):
    with pytest.raises(ValueError, match="Target column not found"):
        DatasetPipeline(make_csv(tmp_path), "unknown").prepare()


def test_invalid_scaling_method_rejected(tmp_path):
    with pytest.raises(ValueError, match="Method must be"):
        DatasetPipeline(
            make_csv(tmp_path), "marks", scaling_method="unknown"
        ).prepare()


def test_invalid_imputation_strategy_rejected(tmp_path):
    with pytest.raises(ValueError, match="Invalid imputation"):
        DatasetPipeline(
            make_csv(tmp_path), "marks", imputation_strategy="unknown"
        ).prepare()


def test_pipeline_rejects_missing_target_values(tmp_path):
    path = tmp_path / "missing_target.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["feature", "target"])
        writer.writerows([[1, 10], [2, ""], [3, 30], [4, 40]])
    with pytest.raises(ValueError, match="Target column contains missing"):
        DatasetPipeline(path, "target").prepare()
