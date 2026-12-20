import numpy as np

from core.tensor import Tensor
from core.layers import Dense
from core.losses import MeanSquaredError


class Trainer:
    """Train a NeuralNetwork with validation and early stopping."""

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

    def _get_weights(self):
        """Create independent copies of trainable parameters."""
        weights = []

        for layer in self.model.layers:
            if isinstance(layer, Dense):
                weights.append((
                    layer,
                    layer.weights.data.copy(),
                    layer.bias.data.copy()
                ))

        return weights

    def _restore_weights(self, weights):
        """Restore a previously saved model state."""
        for layer, saved_weights, saved_bias in weights:
            layer.weights.data[...] = saved_weights
            layer.bias.data[...] = saved_bias

    def save_checkpoint(self, path):
        """Save model parameters to an NPZ checkpoint."""
        parameters = {}

        dense_index = 0

        for layer in self.model.layers:
            if isinstance(layer, Dense):
                parameters[f"weights_{dense_index}"] = (
                    layer.weights.data.copy()
                )
                parameters[f"bias_{dense_index}"] = (
                    layer.bias.data.copy()
                )
                dense_index += 1

        with open(path, "wb") as file:
            np.savez(file, **parameters)

    def load_checkpoint(self, path):
        """Load model parameters from an NPZ checkpoint."""
        with np.load(path, allow_pickle=False) as checkpoint:
            dense_layers = [
                layer for layer in self.model.layers
                if isinstance(layer, Dense)
            ]

            expected_keys = set()

            for index in range(len(dense_layers)):
                expected_keys.add(f"weights_{index}")
                expected_keys.add(f"bias_{index}")

            if set(checkpoint.files) != expected_keys:
                raise ValueError("Checkpoint does not match model layers.")

            for index, layer in enumerate(dense_layers):
                saved_weights = checkpoint[f"weights_{index}"]
                saved_bias = checkpoint[f"bias_{index}"]

                if saved_weights.shape != layer.weights.shape:
                    raise ValueError("Checkpoint weight shape mismatch.")

                if saved_bias.shape != layer.bias.shape:
                    raise ValueError("Checkpoint bias shape mismatch.")

            for index, layer in enumerate(dense_layers):
                layer.weights.data[...] = checkpoint[f"weights_{index}"]
                layer.bias.data[...] = checkpoint[f"bias_{index}"]

    def fit(
        self,
        inputs,
        targets,
        epochs=100,
        batch_size=None,
        shuffle=True,
        seed=42,
        validation_data=None,
        validation_split=0.0,
        patience=None,
        min_delta=0.0,
        restore_best_weights=True,
        checkpoint_path=None,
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

        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("Training data must contain finite values.")

        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
            raise ValueError("Epochs must be a positive integer.")

        if batch_size is None:
            batch_size = len(x)

        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise ValueError("Batch size must be a positive integer.")

        if batch_size <= 0:
            raise ValueError("Batch size must be a positive integer.")

        batch_size = min(batch_size, len(x))

        if not isinstance(validation_split, (int, float)):
            raise ValueError("Validation split must be a number.")

        if not 0 <= validation_split < 1:
            raise ValueError("Validation split must be between 0 and 1.")

        if validation_data is not None and validation_split > 0:
            raise ValueError(
                "Use validation_data or validation_split, not both."
            )

        if patience is not None:
            if (
                not isinstance(patience, int)
                or isinstance(patience, bool)
                or patience <= 0
            ):
                raise ValueError("Patience must be a positive integer.")

        if not isinstance(min_delta, (int, float)) or min_delta < 0:
            raise ValueError("min_delta must be non-negative.")

        if not np.isfinite(min_delta):
            raise ValueError("min_delta must be finite.")

        if patience is not None and validation_data is None and validation_split == 0:
            raise ValueError(
                "Early stopping requires validation data or validation_split."
            )

        rng = np.random.default_rng(seed)

        # Create validation split if requested.
        if validation_split > 0:
            if len(x) < 2:
                raise ValueError(
                    "At least two samples are needed for validation split."
                )

            indices = rng.permutation(len(x))
            validation_count = max(1, int(len(x) * validation_split))

            if validation_count >= len(x):
                raise ValueError("Validation split leaves no training samples.")

            val_indices = indices[:validation_count]
            train_indices = indices[validation_count:]

            val_x = x[val_indices]
            val_y = y[val_indices]

            x = x[train_indices]
            y = y[train_indices]

        elif validation_data is not None:
            if not isinstance(validation_data, (tuple, list)) or len(validation_data) != 2:
                raise ValueError("validation_data must contain inputs and targets.")

            val_x = np.asarray(validation_data[0], dtype=float)
            val_y = np.asarray(validation_data[1], dtype=float)

            if val_x.ndim == 1:
                val_x = val_x.reshape(-1, 1)

            if val_y.ndim == 1:
                val_y = val_y.reshape(-1, 1)

            if val_x.ndim != 2 or val_y.ndim != 2:
                raise ValueError("Validation inputs and targets must be 2D.")

            if len(val_x) == 0 or len(val_x) != len(val_y):
                raise ValueError("Validation data must have matching samples.")

            if not np.all(np.isfinite(val_x)) or not np.all(np.isfinite(val_y)):
                raise ValueError("Validation data must contain finite values.")

        else:
            val_x = None
            val_y = None

        if batch_size > len(x):
            batch_size = len(x)

        # Check trainable parameters.
        self._get_parameters()

        history = {
            "loss": [],
            "val_loss": [],
            "best_epoch": None,
            "stopped_epoch": None,
        }

        best_loss = float("inf")
        best_weights = None
        wait = 0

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

            # Calculate training loss.
            train_predictions = self.model.forward(Tensor(x)).data
            epoch_loss = self.loss_fn.forward(train_predictions, y)

            history["loss"].append(float(epoch_loss))

            # Calculate validation loss.
            if val_x is not None:
                val_predictions = self.model.forward(Tensor(val_x)).data
                val_loss = self.loss_fn.forward(val_predictions, val_y)
                history["val_loss"].append(float(val_loss))
                monitored_loss = val_loss
            else:
                monitored_loss = epoch_loss

            # Save best model state.
            if monitored_loss < best_loss - min_delta:
                best_loss = float(monitored_loss)
                best_weights = self._get_weights()
                history["best_epoch"] = epoch + 1
                wait = 0

                if checkpoint_path is not None:
                    self.save_checkpoint(checkpoint_path)

            else:
                if patience is not None:
                    wait += 1

                    if wait >= patience:
                        history["stopped_epoch"] = epoch + 1
                        break

        # Restore best model weights.
        if restore_best_weights and best_weights is not None:
            self._restore_weights(best_weights)

        return history