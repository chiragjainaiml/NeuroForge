import numpy as np
import pytest

from core.tensor import Tensor
from models.neural_network import NeuralNetwork


def build_model():
    return (
        NeuralNetwork()
        .add_dense(3, 4, seed=42)
        .add_activation("relu")
        .add_dense(4, 2, seed=43)
        .add_activation("softmax")
    )


def test_model_creation():
    model = NeuralNetwork()
    assert len(model.layers) == 0


def test_model_architecture():
    model = build_model()
    assert len(model.layers) == 4


def test_model_single_input():
    model = build_model()
    output = model(Tensor([1, 2, 3]))

    assert output.shape == (2,)
    np.testing.assert_allclose(np.sum(output.data), 1.0)


def test_model_batch_input():
    model = build_model()
    inputs = Tensor([[1, 2, 3], [4, 5, 6]])

    output = model(inputs)

    assert output.shape == (2, 2)
    np.testing.assert_allclose(
        np.sum(output.data, axis=1),
        [1.0, 1.0]
    )


def test_invalid_activation():
    model = NeuralNetwork()

    with pytest.raises(ValueError):
        model.add_activation("unknown")


def test_model_returns_tensor():
    model = build_model()
    output = model([1, 2, 3])

    assert isinstance(output, Tensor)


def test_model_summary(capsys):
    model = build_model()
    model.summary()

    captured = capsys.readouterr()
    assert "NeuroForge Neural Network" in captured.out
    assert "DENSE" in captured.out