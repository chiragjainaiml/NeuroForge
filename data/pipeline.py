"""End-to-end CSV dataset preparation pipeline for NeuroForge."""

from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from data.csv_dataset import CSVDataset
from data.dataset_validator import DatasetValidator
from data.torch_dataset import RegressionDataset
from preprocessing.dataset_split import split_dataset
from preprocessing.feature_scaler import FeatureScaler
from preprocessing.missing_values import MissingValueImputer


class DatasetPipeline:
    """Load, validate, split, impute, scale, and wrap a CSV regression dataset.

    Imputer and scaler are fitted on training data only to prevent data leakage.
    """

    def __init__(
        self,
        file_path,
        target_column,
        test_size=0.2,
        random_state=42,
        imputation_strategy="mean",
        fill_value=0,
        scaling_method="standard",
        batch_size=32,
    ):
        if not target_column:
            raise ValueError("target_column is required.")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        self.file_path = Path(file_path)
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state
        self.imputation_strategy = imputation_strategy
        self.fill_value = fill_value
        self.scaling_method = scaling_method
        self.batch_size = batch_size

        self.dataset_ = None
        self.imputer_ = None
        self.scaler_ = None
        self.result_ = None

    def prepare(self):
        """Prepare the dataset and return arrays, PyTorch datasets and loaders."""
        dataset = CSVDataset(self.file_path, self.target_column)
        X, y = dataset.load()
        DatasetValidator.validate(X, y)

        X_train, X_test, y_train, y_test = split_dataset(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
        )

        imputer = MissingValueImputer(
            strategy=self.imputation_strategy,
            fill_value=self.fill_value,
        )
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)

        scaler = FeatureScaler(method=self.scaling_method)
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        train_dataset = RegressionDataset(X_train, y_train)
        test_dataset = RegressionDataset(X_test, y_test)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
        )

        result = {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "train_dataset": train_dataset,
            "test_dataset": test_dataset,
            "train_loader": train_loader,
            "test_loader": test_loader,
            "feature_names": list(dataset.feature_names),
            "summary": {
                "total_samples": int(len(X)),
                "total_features": int(X.shape[1]),
                "train_samples": int(len(X_train)),
                "test_samples": int(len(X_test)),
                "missing_values_before_imputation": int(np.isnan(X).sum()),
                "missing_values_after_imputation": int(
                    np.isnan(X_train).sum() + np.isnan(X_test).sum()
                ),
                "target_column": self.target_column,
                "scaling_method": self.scaling_method,
                "imputation_strategy": self.imputation_strategy,
            },
        }

        self.dataset_ = dataset
        self.imputer_ = imputer
        self.scaler_ = scaler
        self.result_ = result
        return result

    def get_loaders(self):
        """Return (train_loader, test_loader); call prepare() first."""
        if self.result_ is None:
            raise RuntimeError("Call prepare() before requesting data loaders.")
        return self.result_["train_loader"], self.result_["test_loader"]
