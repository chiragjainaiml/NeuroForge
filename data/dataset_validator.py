import numpy as np


class DatasetValidator:

    @staticmethod
    def validate(X, y=None):
        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("Features must be a 2D array.")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("Dataset cannot be empty.")

        if np.isinf(X).any():
            raise ValueError("Features contain infinite values.")

        if y is not None:
            y = np.asarray(y)

            if y.ndim != 1:
                raise ValueError("Target must be a 1D array.")

            if len(X) != len(y):
                raise ValueError("Features and targets have different lengths.")

            if not np.issubdtype(y.dtype, np.number):
                raise ValueError("Targets must be numeric.")

            if not np.isfinite(y).all():
                raise ValueError("Targets contain missing or infinite values.")

        return True

    @staticmethod
    def summary(X, y=None):
        X = np.asarray(X, dtype=float)

        return {
            "samples": int(X.shape[0]),
            "features": int(X.shape[1]),
            "missing_values": int(np.isnan(X).sum()),
            "has_target": y is not None,
        }