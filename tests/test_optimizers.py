import numpy as np
import pytest

from core.tensor import Tensor
from optimizers import SGD, Adam


def test_sgd_updates_parameter():
    parameter = Tensor(np.array([1.0, 2.0]))
    gradient = np.array([0.5, 1.0])

    optimizer = SGD(learning_rate=0.1)
    optimizer.step([(parameter, gradient)])

    np.testing.assert_allclose(
        parameter.data,
        np.array([0.95, 1.90])
    )


def test_sgd_momentum():
    parameter = Tensor(np.array([1.0]))

    optimizer = SGD(learning_rate=0.1, momentum=0.9)

    optimizer.step([(parameter, np.array([1.0]))])
    optimizer.step([(parameter, np.array([1.0]))])

    np.testing.assert_allclose(
        parameter.data,
        np.array([0.71])
    )


def test_sgd_zero_state():
    parameter = Tensor(np.array([1.0]))
    optimizer = SGD(momentum=0.9)

    optimizer.step([(parameter, np.array([1.0]))])
    optimizer.zero_state()

    assert optimizer.velocity == {}


def test_adam_updates_parameter():
    parameter = Tensor(np.array([1.0]))
    optimizer = Adam(learning_rate=0.01)

    optimizer.step([(parameter, np.array([0.5]))])

    assert parameter.data[0] < 1.0


def test_adam_multiple_steps():
    parameter = Tensor(np.array([1.0]))
    optimizer = Adam(learning_rate=0.01)

    for _ in range(10):
        optimizer.step([(parameter, np.array([0.5]))])

    assert parameter.data[0] < 1.0


def test_adam_zero_state():
    parameter = Tensor(np.array([1.0]))
    optimizer = Adam()

    optimizer.step([(parameter, np.array([0.5]))])
    optimizer.zero_state()

    assert optimizer.m == {}
    assert optimizer.v == {}
    assert optimizer.t == 0


def test_gradient_shape_mismatch():
    parameter = Tensor(np.array([1.0, 2.0]))
    optimizer = SGD()

    with pytest.raises(ValueError):
        optimizer.step([(parameter, np.array([1.0]))])


def test_invalid_learning_rate():
    with pytest.raises(ValueError):
        SGD(learning_rate=0)

    with pytest.raises(ValueError):
        Adam(learning_rate=-0.1)


def test_adam_empty_parameters():
    optimizer = Adam()
    optimizer.step([])

    assert optimizer.t == 0