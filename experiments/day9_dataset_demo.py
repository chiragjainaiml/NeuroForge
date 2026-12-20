import csv
from pathlib import Path
import numpy as np

from data.csv_dataset import CSVDataset
from data.dataset_validator import DatasetValidator
from preprocessing.missing_values import MissingValueImputer
from preprocessing.feature_scaler import FeatureScaler
from preprocessing.dataset_split import split_dataset


def main():
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    csv_path = output_dir / "day9_sample.csv"

    sample_data = [
        ["hours", "practice", "score"],
        [2, 3, 40],
        [4, 5, 55],
        [6, 7, 70],
        [8, 8, 82],
        [10, 9, 95],
        [3, 4, 48],
        [5, 6, 65],
        [7, 8, 78],
        [9, 9, 90],
        [4, "", 58],
        [6, 7, 72],
        [8, 8, 85],
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerows(sample_data)

    dataset = CSVDataset(csv_path, target_column="score")
    X, y = dataset.load()

    DatasetValidator.validate(X, y)
    summary = DatasetValidator.summary(X, y)

    X_train, X_test, y_train, y_test = split_dataset(
        X, y, test_size=0.25, random_state=42
    )

    # Fit preprocessing only on training data.
    imputer = MissingValueImputer(strategy="mean")
    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    scaler = FeatureScaler(method="standard")
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("\n========== NEUROFORGE DAY 9 ==========")
    print("Dataset loaded successfully")
    print(f"Feature names: {dataset.feature_names}")
    print(f"Total samples: {summary['samples']}")
    print(f"Total features: {summary['features']}")
    print(f"Missing values found: {summary['missing_values']}")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Training target shape: {y_train.shape}")
    print(f"Testing target shape: {y_test.shape}")
    print(
        "Missing values remaining:",
        int(np.isnan(X_train).sum() + np.isnan(X_test).sum())
    )
    print(f"Scaled training shape: {X_train.shape}")
    print(f"Scaled testing shape: {X_test.shape}")
    print(f"First scaled row: {X_train[0]}")
    print(f"CSV saved at: {csv_path}")
    print("======================================\n")


if __name__ == "__main__":
    main()