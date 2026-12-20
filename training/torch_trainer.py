import copy

import torch
from torch import nn


class TorchTrainer:
    """Train a PyTorch model using Adam and MSE loss."""

    def __init__(self, learning_rate=0.01, patience=15):
        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")
        if patience < 1:
            raise ValueError("Patience must be at least 1.")

        self.learning_rate = learning_rate
        self.patience = patience
        self.criterion = nn.MSELoss()

    def _run_validation(self, model, loader):
        model.eval()
        total_loss = 0.0
        total_samples = 0

        with torch.no_grad():
            for features, targets in loader:
                predictions = model(features)
                loss = self.criterion(predictions, targets)
                batch_size = features.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size

        if total_samples == 0:
            raise ValueError("Validation DataLoader is empty.")

        return total_loss / total_samples

    def fit(self, model, train_loader, val_loader=None, epochs=100):
        if epochs < 1:
            raise ValueError("Epochs must be at least 1.")

        optimizer = torch.optim.Adam(
            model.parameters(), lr=self.learning_rate
        )

        history = {"train_loss": [], "val_loss": []}
        best_loss = float("inf")
        best_state = None
        epochs_without_improvement = 0

        for _ in range(epochs):
            model.train()
            total_loss = 0.0
            total_samples = 0

            for features, targets in train_loader:
                optimizer.zero_grad()

                predictions = model(features)
                loss = self.criterion(predictions, targets)

                loss.backward()
                optimizer.step()

                batch_size = features.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size

            if total_samples == 0:
                raise ValueError("Training DataLoader is empty.")

            train_loss = total_loss / total_samples
            history["train_loss"].append(train_loss)

            if val_loader is not None:
                val_loss = self._run_validation(model, val_loader)
                history["val_loss"].append(val_loss)
                monitored_loss = val_loss
            else:
                monitored_loss = train_loss

            if monitored_loss < best_loss:
                best_loss = monitored_loss
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= self.patience:
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        return history