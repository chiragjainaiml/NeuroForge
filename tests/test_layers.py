import numpy as np
import pytest

from core.tensor import Tensor
from core.layers import Dense


def test_dense_layer_dimensions():
    layer = Dense(3, 2, seed=42)

    assert layer.weights.shape == (3, 2)
    assert layer.bias.shape == (2,)


def test_dense_layer_single_input():
    layer = Dense(3, 2, seed=42)

    output = layer.forward(Tensor([1, 2, 3]))

    assert output.shape == (2,)


def test_dense_layer_batch_input():
    layer = Dense(3, 2, seed=42)

    inputs = Tensor([[1, 2, 3], [4, 5, 6]])
    output = layer(inputs)

    assert output.shape == (2, 2)


def test_dense_layer_output_values():
    layer = Dense(2, 1, seed=42)

    layer.weights = Tensor([[2], [3]])
    layer.bias = Tensor([1])

    output = layer(Tensor([4, 5]))

    np.testing.assert_array_equal(output.data, [24])


def test_dense_layer_invalid_input_features():
    layer = Dense(3, 2, seed=42)

    with pytest.raises(ValueError):
        layer(Tensor([1, 2]))


def test_dense_layer_invalid_dimensions():
    with pytest.raises(ValueError):
        Dense(0, 2)


def test_dense_layer_reproducible_weights():
    layer1 = Dense(3, 2, seed=42)
    layer2 = Dense(3, 2, seed=42)

    np.testing.assert_array_equal(
        layer1.weights.data,
        layer2.weights.data
    )