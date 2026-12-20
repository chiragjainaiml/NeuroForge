import numpy as np


def split_dataset(X, y=None, test_size=0.2, random_state=42):
    X = np.asarray(X, dtype=float)

    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("X must have at least two samples.")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    # NaN is allowed here because it will be handled by the imputer.
    if np.isinf(X).any():
        raise ValueError("X contains infinite values.")

    if y is not None:
        y = np.asarray(y)

        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("Invalid target array.")

        if not np.isfinite(y).all():
            raise ValueError("Targets contain missing or infinite values.")

    test_count = int(np.ceil(len(X) * test_size))
    test_count = max(1, min(test_count, len(X) - 1))

    rng = np.random.default_rng(random_state)
    indices = rng.permutation(len(X))

    test_indices = indices[:test_count]
    train_indices = indices[test_count:]

    X_train = X[train_indices]
    X_test = X[test_indices]

    if y is None:
        return X_train, X_test

    return (
        X_train,
        X_test,
        y[train_indices],
        y[test_indices]
    )