import numpy as np

from core.layers import Dense
from core.tensor import Tensor


def numerical_gradient(layer, x, upstream, param, index, eps=1e-5):
    # Tensor ke andar ka NumPy array access karo
    data = param.data
    original = data[index]

    data[index] = original + eps
    output_plus = layer.forward(Tensor(x)).data
    loss_plus = np.sum(output_plus * upstream)

    data[index] = original - eps
    output_minus = layer.forward(Tensor(x)).data
    loss_minus = np.sum(output_minus * upstream)

    data[index] = original

    return (loss_plus - loss_minus) / (2 * eps)


def test_dense_weight_gradient():
    np.random.seed(42)

    layer = Dense(2, 2)
    x = np.array([[0.5, -0.3]])
    upstream = np.array([[0.7, -0.2]])

    layer.forward(Tensor(x))
    layer.backward(upstream)

    analytical = layer.grad_weights[0, 0]

    numerical = numerical_gradient(
        layer, x, upstream, layer.weights, (0, 0)
    )

    assert np.isclose(analytical, numerical, atol=1e-5)


def test_dense_bias_gradient():
    np.random.seed(42)

    layer = Dense(2, 2)
    x = np.array([[0.5, -0.3]])
    upstream = np.array([[0.7, -0.2]])

    layer.forward(Tensor(x))
    layer.backward(upstream)

    analytical = layer.grad_bias[0]

    numerical = numerical_gradient(
        layer, x, upstream, layer.bias, (0,)
    )

    assert np.isclose(analytical, numerical, atol=1e-5)