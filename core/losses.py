import numpy as np


class MeanSquaredError:
    """Mean Squared Error loss for regression tasks."""

    def forward(self, predictions, targets):
        predictions = np.asarray(predictions, dtype=float)
        targets = np.asarray(targets, dtype=float)

        if predictions.shape != targets.shape:
            raise ValueError(
                "Predictions and targets must have the same shape."
            )

        if predictions.size == 0:
            raise ValueError("Predictions cannot be empty.")

        self._predictions = predictions
        self._targets = targets

        return float(np.mean((predictions - targets) ** 2))

    def backward(self, predictions=None, targets=None):
        if predictions is None:
            predictions = self._predictions
        if targets is None:
            targets = self._targets

        predictions = np.asarray(predictions, dtype=float)
        targets = np.asarray(targets, dtype=float)

        if predictions.shape != targets.shape:
            raise ValueError(
                "Predictions and targets must have the same shape."
            )

        if predictions.size == 0:
            raise ValueError("Predictions cannot be empty.")

        return 2.0 * (predictions - targets) / predictions.size