import csv
import numpy as np
import pytest

from data.csv_dataset import CSVDataset
from data.dataset_validator import DatasetValidator
from preprocessing.missing_values import MissingValueImputer
from preprocessing.feature_scaler import FeatureScaler
from preprocessing.dataset_split import split_dataset


def create_csv(tmp_path):
    path = tmp_path / "sample.csv"

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["age", "hours", "score"])
        writer.writerow([18, 2, 60])
        writer.writerow([19, "", 70])
        writer.writerow([20, 5, 80])

    return path


def test_csv_dataset_loads_features_and_target(tmp_path):
    dataset = CSVDataset(create_csv(tmp_path), "score")
    X, y = dataset.load()

    assert X.shape == (3, 2)
    assert y.shape == (3,)
    assert dataset.feature_names == ["age", "hours"]


def test_csv_dataset_detects_missing_values(tmp_path):
    dataset = CSVDataset(create_csv(tmp_path), "score")
    X, y = dataset.load()

    assert np.isnan(X).sum() == 1
    assert len(y) == 3


def test_dataset_validator_accepts_valid_data():
    X = np.array([[1, 2], [3, 4]], dtype=float)
    y = np.array([5, 6])

    assert DatasetValidator.validate(X, y) is True


def test_dataset_validator_rejects_mismatched_targets():
    X = np.array([[1, 2], [3, 4]])
    y = np.array([5])

    with pytest.raises(ValueError):
        DatasetValidator.validate(X, y)


def test_missing_value_imputer_mean():
    X = np.array([[1, 2], [3, np.nan], [5, 6]])
    result = MissingValueImputer("mean").fit_transform(X)

    assert result[1, 1] == 4
    assert not np.isnan(result).any()


def test_missing_value_imputer_median():
    X = np.array([[1, 2], [3, np.nan], [9, 8]])
    result = MissingValueImputer("median").fit_transform(X)

    assert result[1, 1] == 5


def test_imputer_rejects_all_missing_column():
    X = np.array([[np.nan, 2], [np.nan, 4]])

    with pytest.raises(ValueError):
        MissingValueImputer("mean").fit(X)


def test_standard_scaler():
    X = np.array([[1, 10], [3, 20], [5, 30]], dtype=float)
    result = FeatureScaler("standard").fit_transform(X)

    assert np.allclose(result.mean(axis=0), [0, 0])
    assert np.allclose(result.std(axis=0), [1, 1])


def test_minmax_scaler():
    X = np.array([[10, 100], [20, 200], [30, 300]], dtype=float)
    result = FeatureScaler("minmax").fit_transform(X)

    assert np.allclose(result.min(axis=0), [0, 0])
    assert np.allclose(result.max(axis=0), [1, 1])


def test_train_test_split_shapes_and_reproducibility():
    X = np.arange(40, dtype=float).reshape(20, 2)
    y = np.arange(20, dtype=float)

    first = split_dataset(X, y, test_size=0.25, random_state=42)
    second = split_dataset(X, y, test_size=0.25, random_state=42)

    X_train, X_test, y_train, y_test = first

    assert X_train.shape == (15, 2)
    assert X_test.shape == (5, 2)
    assert y_train.shape == (15,)
    assert y_test.shape == (5,)
    assert np.array_equal(X_train, second[0])
    assert np.array_equal(X_test, second[1])