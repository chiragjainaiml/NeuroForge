import numpy as np
import pytest

from core.layers import Dense
from models.neural_network import NeuralNetwork


def test_dense_backward_gradient_shapes():
    layer = Dense(3, 2, seed=42)

    layer.forward([[1, 2, 3], [4, 5, 6]])
    grad_input = layer.backward([[1, 1], [1, 1]])

    assert grad_input.shape == (2, 3)
    assert layer.grad_weights.shape == (3, 2)
    assert layer.grad_bias.shape == (2,)


def test_dense_backward_single_input():
    layer = Dense(3, 2, seed=42)

    layer.forward([1, 2, 3])
    grad_input = layer.backward([1, 1])

    assert grad_input.shape == (3,)


def test_dense_backward_requires_forward():
    layer = Dense(3, 2)

    with pytest.raises(RuntimeError):
        layer.backward([1, 1])


def test_network_backward():
    model = (
        NeuralNetwork()
        .add_dense(3, 4, seed=42)
        .add_activation("relu")
        .add_dense(4, 2, seed=43)
        .add_activation("softmax")
    )

    output = model([0.5, 0.8, 0.2])
    grad_input = model.backward(np.array([1.0, -1.0]))

    assert output.shape == (2,)
    assert grad_input.shape == (3,)
    assert np.all(np.isfinite(grad_input))


def test_network_backward_batch():
    model = (
        NeuralNetwork()
        .add_dense(3, 4, seed=42)
        .add_activation("relu")
        .add_dense(4, 2, seed=43)
        .add_activation("softmax")
    )

    model([[0.5, 0.8, 0.2], [0.1, 0.4, 0.9]])

    grad_input = model.backward(
        np.array([[1.0, -1.0], [-1.0, 1.0]])
    )

    assert grad_input.shape == (2, 3)


def test_zero_grad():
    layer = Dense(2, 1, seed=42)

    layer.forward([1, 2])
    layer.backward([1])

    layer.zero_grad()

    np.testing.assert_array_equal(
        layer.grad_weights,
        np.zeros((2, 1))
    )
    np.testing.assert_array_equal(
        layer.grad_bias,
        np.zeros(1)
    )


def test_network_backward_requires_forward():
    model = NeuralNetwork().add_dense(3, 2, seed=42)

    with pytest.raises(RuntimeError):
        model.backward([1, 1])