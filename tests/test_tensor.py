import numpy as np
import pytest

from core.tensor import Tensor


def test_tensor_creation():
    tensor = Tensor([1, 2, 3])
    assert tensor.shape == (3,)
    assert tensor.ndim == 1
    assert tensor.size == 3


def test_tensor_addition():
    result = Tensor([1, 2]) + Tensor([3, 4])
    np.testing.assert_array_equal(result.data, [4, 6])


def test_tensor_multiplication():
    result = Tensor([2, 3]) * Tensor([4, 5])
    np.testing.assert_array_equal(result.data, [8, 15])


def test_tensor_scalar_multiplication():
    result = Tensor([2, 3]) * 2
    np.testing.assert_array_equal(result.data, [4, 6])


def test_matrix_multiplication():
    a = Tensor([[1, 2], [3, 4]])
    b = Tensor([[5, 6], [7, 8]])

    result = a.matmul(b)

    np.testing.assert_array_equal(
        result.data,
        [[19, 22], [43, 50]]
    )


def test_transpose():
    tensor = Tensor([[1, 2, 3], [4, 5, 6]])

    result = tensor.T

    assert result.shape == (3, 2)
    np.testing.assert_array_equal(
        result.data,
        [[1, 4], [2, 5], [3, 6]]
    )


def test_invalid_matrix_multiplication():
    a = Tensor([[1, 2, 3]])
    b = Tensor([[1, 2, 3]])

    with pytest.raises(ValueError):
        a.matmul(b)