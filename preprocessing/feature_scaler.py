import numpy as np


class FeatureScaler:

    def __init__(self, method="standard"):
        if method not in ("standard", "minmax"):
            raise ValueError("Method must be standard or minmax.")

        self.method = method
        self.parameters_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")

        if not np.isfinite(X).all():
            raise ValueError("Input cannot contain NaN or infinity.")

        if self.method == "standard":
            first = X.mean(axis=0)
            scale = X.std(axis=0)
        else:
            first = X.min(axis=0)
            scale = X.max(axis=0) - first

        scale[scale == 0] = 1.0
        self.parameters_ = (first, scale)

        return self

    def transform(self, X):
        if self.parameters_ is None:
            raise ValueError("Scaler must be fitted first.")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[1] != len(self.parameters_[0]):
            raise ValueError("Input feature dimensions do not match.")

        if not np.isfinite(X).all():
            raise ValueError("Input cannot contain NaN or infinity.")

        first, scale = self.parameters_
        return (X - first) / scale

    def fit_transform(self, X):
        return self.fit(X).transform(X)