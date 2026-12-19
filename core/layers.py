import numpy as np

from core.tensor import Tensor


class Dense:
    """A fully connected neural network layer."""

    def __init__(self, input_features, output_features, seed=None):
        if input_features <= 0 or output_features <= 0:
            raise ValueError("Layer dimensions must be positive.")

        self.input_features = input_features
        self.output_features = output_features

        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / input_features)

        self.weights = Tensor(
            rng.normal(
                0.0,
                scale,
                size=(input_features, output_features)
            )
        )

        self.bias = Tensor(np.zeros(output_features))

        self.grad_weights = np.zeros(
            (input_features, output_features)
        )
        self.grad_bias = np.zeros(output_features)
        self._last_input = None

    def forward(self, inputs):
        if not isinstance(inputs, Tensor):
            inputs = Tensor(inputs)

        if inputs.ndim not in (1, 2):
            raise ValueError("Input must be a vector or a 2D batch.")

        if inputs.shape[-1] != self.input_features:
            raise ValueError(
                f"Expected {self.input_features} input features, "
                f"got {inputs.shape[-1]}."
            )

        self._last_input = inputs.data.copy()
        return inputs.matmul(self.weights) + self.bias

    def backward(self, grad_output):
        """Calculate gradients and return gradient for previous layer."""
        if self._last_input is None:
            raise RuntimeError("Call forward() before backward().")

        grad = np.asarray(grad_output, dtype=np.float64)
        single_input = self._last_input.ndim == 1

        inputs = (
            self._last_input.reshape(1, -1)
            if single_input else self._last_input
        )
        grad_batch = grad.reshape(1, -1) if grad.ndim == 1 else grad

        if grad_batch.shape != (inputs.shape[0], self.output_features):
            raise ValueError("Gradient shape does not match layer output.")

        self.grad_weights = inputs.T @ grad_batch
        self.grad_bias = np.sum(grad_batch, axis=0)

        grad_input = grad_batch @ self.weights.data.T

        if single_input:
            grad_input = grad_input.reshape(-1)

        return grad_input

    def zero_grad(self):
        """Reset stored gradients."""
        self.grad_weights.fill(0)
        self.grad_bias.fill(0)

    def __call__(self, inputs):
        return self.forward(inputs)