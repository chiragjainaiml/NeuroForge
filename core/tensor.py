import numpy as np


class Tensor:
    """A lightweight NumPy-backed tensor for NeuroForge."""

    def __init__(self, data):
        if isinstance(data, Tensor):
            data = data.data

        self.data = np.asarray(data, dtype=np.float64)

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    def __add__(self, other):
        other_data = other.data if isinstance(other, Tensor) else other
        return Tensor(self.data + other_data)

    def __mul__(self, other):
        other_data = other.data if isinstance(other, Tensor) else other
        return Tensor(self.data * other_data)

    def matmul(self, other):
        other_data = other.data if isinstance(other, Tensor) else other
        return Tensor(self.data @ other_data)

    @property
    def T(self):
        return Tensor(self.data.T)

    def __repr__(self):
        return f"Tensor({self.data!r})"