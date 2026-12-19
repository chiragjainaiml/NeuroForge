import numpy as np

from core.tensor import Tensor


def relu(inputs):
    """ReLU: converts negative values to zero."""
    data = inputs.data if isinstance(inputs, Tensor) else inputs
    return Tensor(np.maximum(data, 0))


def sigmoid(inputs):
    """Sigmoid: maps values between 0 and 1."""
    data = inputs.data if isinstance(inputs, Tensor) else inputs
    data = np.asarray(data, dtype=np.float64)

    # Clipping keeps exponential calculations numerically stable.
    data = np.clip(data, -500, 500)

    return Tensor(1.0 / (1.0 + np.exp(-data)))


def tanh(inputs):
    """Tanh: maps values between -1 and 1."""
    data = inputs.data if isinstance(inputs, Tensor) else inputs
    return Tensor(np.tanh(data))


def softmax(inputs, axis=-1):
    """Softmax: converts values into probabilities."""
    data = inputs.data if isinstance(inputs, Tensor) else inputs
    data = np.asarray(data, dtype=np.float64)

    shifted = data - np.max(data, axis=axis, keepdims=True)
    exponentials = np.exp(shifted)
    probabilities = exponentials / np.sum(
        exponentials, axis=axis, keepdims=True
    )

    return Tensor(probabilities)
