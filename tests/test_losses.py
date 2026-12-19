import numpy as np
import pytest

from core.losses import MeanSquaredError


def test_mse_forward():
    loss = MeanSquaredError()
    result = loss.forward(
        np.array([[2.0], [4.0]]),
        np.array([[1.0], [2.0]])
    )
    assert result == pytest.approx(2.5)


def test_mse_backward():
    loss = MeanSquaredError()
    predictions = np.array([[2.0], [4.0]])
    targets = np.array([[1.0], [2.0]])

    loss.forward(predictions, targets)
    gradient = loss.backward()

    np.testing.assert_allclose(
        gradient,
        np.array([[1.0], [2.0]])
    )


def test_mse_shape_mismatch():
    loss = MeanSquaredError()

    with pytest.raises(ValueError):
        loss.forward(
            np.array([[1.0], [2.0]]),
            np.array([[1.0]])
        )