import numpy as np

from core.layers import Dense
from core.activations import relu, sigmoid, tanh, softmax
from core.tensor import Tensor


ACTIVATIONS = {
    "relu": relu,
    "sigmoid": sigmoid,
    "tanh": tanh,
    "softmax": softmax,
}


class NeuralNetwork:
    """A sequential neural network with manual backpropagation."""

    def __init__(self):
        self.layers = []
        self._cache = []

    def add_dense(self, input_features, output_features, seed=None):
        layer = Dense(input_features, output_features, seed=seed)
        self.layers.append(layer)
        return self

    def add_activation(self, name):
        name = name.lower()

        if name not in ACTIVATIONS:
            raise ValueError(f"Unsupported activation: {name}")

        self.layers.append(ACTIVATIONS[name])
        return self

    def forward(self, inputs):
        if not isinstance(inputs, Tensor):
            inputs = Tensor(inputs)

        output = inputs
        self._cache = []

        for layer in self.layers:
            if isinstance(layer, Dense):
                self._cache.append(("dense", layer, None))
                output = layer.forward(output)
            else:
                self._cache.append(("activation", layer.__name__, output.data.copy()))
                output = layer(output)

        return output

    def backward(self, grad_output):
        """Propagate gradients from output back to input."""
        if not self._cache:
            raise RuntimeError("Call forward() before backward().")

        grad = np.asarray(grad_output, dtype=np.float64)

        for kind, layer, cached_input in reversed(self._cache):
            if kind == "dense":
                grad = layer.backward(grad)
            else:
                name = layer
                x = cached_input

                if name == "relu":
                    derivative = (x > 0).astype(np.float64)
                    grad = grad * derivative

                elif name == "sigmoid":
                    y = sigmoid(x).data
                    grad = grad * y * (1.0 - y)

                elif name == "tanh":
                    y = np.tanh(x)
                    grad = grad * (1.0 - y ** 2)

                elif name == "softmax":
                    y = softmax(x).data
                    grad = y * (
                        grad - np.sum(grad * y, axis=-1, keepdims=True)
                    )

        return grad

    def zero_grad(self):
        for layer in self.layers:
            if isinstance(layer, Dense):
                layer.zero_grad()

    def __call__(self, inputs):
        return self.forward(inputs)

    def summary(self):
        print("\nNeuroForge Neural Network")
        print("-" * 35)

        for index, layer in enumerate(self.layers, start=1):
            if isinstance(layer, Dense):
                print(
                    f"{index}. DENSE "
                    f"({layer.input_features} -> {layer.output_features})"
                )
            else:
                print(f"{index}. {layer.__name__.upper()}")

        print("-" * 35)
        print(f"Total components: {len(self.layers)}")