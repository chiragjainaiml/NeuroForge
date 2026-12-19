import numpy as np

from core.tensor import Tensor
from core.layers import Dense
from core.losses import MeanSquaredError


class Trainer:
    """Train a NeuralNetwork using mini-batch gradient descent."""

    def __init__(self, model, optimizer, loss_fn=None):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn or MeanSquaredError()

    def _get_parameters(self):
        parameters = []

        for layer in self.model.layers:
            if isinstance(layer, Dense):
                parameters.append((layer.weights, layer.grad_weights))
                parameters.append((layer.bias, layer.grad_bias))

        if not parameters:
            raise ValueError("Model has no trainable Dense layers.")

        return parameters

    def fit(
        self,
        inputs,
        targets,
        epochs=100,
        batch_size=None,
        shuffle=True,
        seed=42,
    ):
        x = np.asarray(inputs, dtype=float)
        y = np.asarray(targets, dtype=float)

        if x.ndim == 1:
            x = x.reshape(-1, 1)

        if y.ndim == 1:
            y = y.reshape(-1, 1)

        if x.ndim != 2 or y.ndim != 2:
            raise ValueError("Inputs and targets must be 2D arrays.")

        if len(x) == 0 or len(y) == 0:
            raise ValueError("Training data cannot be empty.")

        if len(x) != len(y):
            raise ValueError("Inputs and targets must have equal samples.")

        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
            raise ValueError("Epochs must be a positive integer.")

        if batch_size is None:
            batch_size = len(x)

        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise ValueError("Batch size must be a positive integer.")

        if batch_size <= 0:
            raise ValueError("Batch size must be a positive integer.")

        if batch_size > len(x):
            batch_size = len(x)

        # Check that the model has trainable parameters.
        self._get_parameters()

        rng = np.random.default_rng(seed)
        history = {"loss": []}

        for epoch in range(epochs):
            indices = np.arange(len(x))

            if shuffle:
                rng.shuffle(indices)

            for start in range(0, len(x), batch_size):
                batch_indices = indices[start:start + batch_size]

                batch_x = x[batch_indices]
                batch_y = y[batch_indices]

                self.model.zero_grad()

                predictions = self.model.forward(Tensor(batch_x)).data

                self.loss_fn.forward(predictions, batch_y)
                loss_gradient = self.loss_fn.backward(
                    predictions, batch_y
                )

                self.model.backward(loss_gradient)

                self.optimizer.step(self._get_parameters())

            # Calculate loss on the complete training dataset.
            full_predictions = self.model.forward(Tensor(x)).data
            epoch_loss = self.loss_fn.forward(full_predictions, y)

            history["loss"].append(epoch_loss)

        return history