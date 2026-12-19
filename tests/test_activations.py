import numpy as np

from core.tensor import Tensor
from core.activations import relu, sigmoid, tanh, softmax


def test_relu():
    result = relu(Tensor([-2, -1, 0, 3]))
    np.testing.assert_array_equal(result.data, [0, 0, 0, 3])


def test_sigmoid():
    result = sigmoid(Tensor([0]))
    np.testing.assert_allclose(result.data, [0.5])


def test_sigmoid_range():
    result = sigmoid(Tensor([-5, 0, 5]))
    assert np.all(result.data >= 0)
    assert np.all(result.data <= 1)


def test_tanh():
    result = tanh(Tensor([0]))
    np.testing.assert_allclose(result.data, [0])


def test_tanh_range():
    result = tanh(Tensor([-2, 0, 2]))
    assert np.all(result.data >= -1)
    assert np.all(result.data <= 1)


def test_softmax_probabilities():
    result = softmax(Tensor([2, 1, 0]))

    assert result.shape == (3,)
    np.testing.assert_allclose(np.sum(result.data), 1.0)


def test_softmax_batch():
    inputs = Tensor([[2, 1, 0], [1, 2, 3]])
    result = softmax(inputs)

    assert result.shape == (2, 3)
    np.testing.assert_allclose(
        np.sum(result.data, axis=1),
        [1.0, 1.0]
    )


def test_softmax_numerical_stability():
    result = softmax(Tensor([1000, 1001, 1002]))

    assert np.all(np.isfinite(result.data))
    np.testing.assert_allclose(np.sum(result.data), 1.0)