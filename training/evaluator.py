import numpy as np

from core.tensor import Tensor
from core.losses import MeanSquaredError


def evaluate(model, inputs, targets, loss_fn=None):
    """Evaluate a model and return loss and predictions."""

    x = np.asarray(inputs, dtype=float)
    y = np.asarray(targets, dtype=float)

    if x.ndim == 1:
        x = x.reshape(-1, 1)

    if y.ndim == 1:
        y = y.reshape(-1, 1)

    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("Inputs and targets must be 2D arrays.")

    if len(x) == 0 or len(x) != len(y):
        raise ValueError("Evaluation data must have matching samples.")

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Evaluation data must contain finite values.")

    predictions = model.forward(Tensor(x)).data

    if predictions.shape != y.shape:
        raise ValueError("Prediction and target shapes must match.")

    loss_function = loss_fn or MeanSquaredError()
    loss = loss_function.forward(predictions, y)

    return {
        "loss": float(loss),
        "predictions": predictions.copy(),
    }