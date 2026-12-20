import numpy as np


class MissingValueImputer:

    def __init__(self, strategy="mean", fill_value=0):
        if strategy not in ("mean", "median", "constant"):
            raise ValueError("Invalid imputation strategy.")

        self.strategy = strategy
        self.fill_value = fill_value
        self.statistics_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")

        if np.isinf(X).any():
            raise ValueError("X cannot contain infinity.")

        # Check all-missing columns before calculating statistics.
        if self.strategy != "constant":
            if np.isnan(X).all(axis=0).any():
                raise ValueError("A column contains only missing values.")

        if self.strategy == "constant":
            self.statistics_ = np.full(
                X.shape[1], float(self.fill_value)
            )
        elif self.strategy == "mean":
            self.statistics_ = np.nanmean(X, axis=0)
        else:
            self.statistics_ = np.nanmedian(X, axis=0)

        return self

    def transform(self, X):
        if self.statistics_ is None:
            raise ValueError("Imputer must be fitted first.")

        X = np.asarray(X, dtype=float).copy()

        if X.ndim != 2 or X.shape[1] != len(self.statistics_):
            raise ValueError("Input feature dimensions do not match.")

        rows, columns = np.where(np.isnan(X))
        X[rows, columns] = self.statistics_[columns]

        return X

    def fit_transform(self, X):
        return self.fit(X).transform(X)