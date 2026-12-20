import copy
from pathlib import Path

import torch
from torch import nn


class AdvancedTorchTrainer:

    def __init__(
        self,
        learning_rate=0.01,
        patience=20,
        scheduler_patience=5,
        device=None
    ):
        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if patience < 1 or scheduler_patience < 0:
            raise ValueError("Invalid patience value.")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is not available.")

        self.learning_rate = learning_rate
        self.patience = patience
        self.scheduler_patience = scheduler_patience
        self.criterion = nn.MSELoss()

    def fit(
        self,
        model,
        train_loader,
        val_loader=None,
        epochs=100,
        checkpoint_path="outputs/day8_best_model.pt"
    ):
        if epochs < 1:
            raise ValueError("Epochs must be at least 1.")

        model.to(self.device)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.learning_rate
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=self.scheduler_patience
        )

        history = {
            "train_loss": [],
            "val_loss": [],
            "learning_rate": []
        }

        best_loss = float("inf")
        best_state = None
        best_epoch = 0
        waiting = 0

        checkpoint = Path(checkpoint_path)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            total_samples = 0

            for features, targets in train_loader:
                features = features.to(self.device)
                targets = targets.to(self.device)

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
                monitored_loss = self.evaluate_loss(model, val_loader)
                history["val_loss"].append(monitored_loss)
            else:
                monitored_loss = train_loss

            scheduler.step(monitored_loss)

            history["learning_rate"].append(
                optimizer.param_groups[0]["lr"]
            )

            if monitored_loss < best_loss:
                best_loss = monitored_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                waiting = 0

                torch.save(
                    {
                        "epoch": epoch,
                        "best_loss": best_loss,
                        "model_state_dict": best_state,
                        "optimizer_state_dict": optimizer.state_dict()
                    },
                    checkpoint
                )
            else:
                waiting += 1

            if waiting >= self.patience:
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        history["best_epoch"] = best_epoch
        history["stopped_epoch"] = len(history["train_loss"])
        history["best_loss"] = best_loss
        history["checkpoint_path"] = str(checkpoint)

        return history

    def evaluate_loss(self, model, data_loader):
        model.to(self.device)
        model.eval()

        total_loss = 0.0
        total_samples = 0

        with torch.no_grad():
            for features, targets in data_loader:
                features = features.to(self.device)
                targets = targets.to(self.device)

                predictions = model(features)
                loss = self.criterion(predictions, targets)

                batch_size = features.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size

        if total_samples == 0:
            raise ValueError("Evaluation DataLoader is empty.")

        return total_loss / total_samples

    def load_checkpoint(self, model, checkpoint_path, optimizer=None):
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device
        )

        model.to(self.device)
        model.load_state_dict(checkpoint["model_state_dict"])

        if optimizer is not None:
            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

        return {
            "epoch": checkpoint["epoch"],
            "best_loss": checkpoint["best_loss"]
        }