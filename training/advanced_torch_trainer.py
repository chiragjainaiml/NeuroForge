"""Advanced PyTorch regression trainer with validation and early stopping."""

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
        device=None,
        weight_decay=0.0,
        gradient_clip_norm=None,
    ):
        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")
        if patience < 1 or scheduler_patience < 0:
            raise ValueError("Invalid patience value.")
        if weight_decay < 0:
            raise ValueError("Weight decay cannot be negative.")
        if gradient_clip_norm is not None and gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive or None.")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is not available.")

        self.learning_rate = float(learning_rate)
        self.patience = int(patience)
        self.scheduler_patience = int(scheduler_patience)
        self.weight_decay = float(weight_decay)
        self.gradient_clip_norm = gradient_clip_norm
        self.criterion = nn.MSELoss()

    def fit(
        self,
        model,
        train_loader,
        val_loader=None,
        epochs=100,
        checkpoint_path="outputs/day11_best_model.pt",
    ):
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("Epochs must be a positive integer.")
        if train_loader is None:
            raise ValueError("train_loader cannot be None.")

        model.to(self.device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=self.scheduler_patience
        )

        history = {"train_loss": [], "val_loss": [], "learning_rate": []}
        best_loss, best_state, best_epoch, waiting = float("inf"), None, 0, 0
        checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
        if checkpoint is not None:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, epochs + 1):
            model.train()
            total_loss, total_samples = 0.0, 0
            for features, targets in train_loader:
                features, targets = features.to(self.device), targets.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                predictions = model(features)
                if predictions.shape != targets.shape:
                    raise ValueError(
                        f"Prediction shape {tuple(predictions.shape)} does not match "
                        f"target shape {tuple(targets.shape)}."
                    )
                loss = self.criterion(predictions, targets)
                loss.backward()
                if self.gradient_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.gradient_clip_norm)
                optimizer.step()
                batch_size = features.size(0)
                total_loss += loss.detach().item() * batch_size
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
            history["learning_rate"].append(optimizer.param_groups[0]["lr"])

            if monitored_loss < best_loss:
                best_loss = monitored_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                waiting = 0
                if checkpoint is not None:
                    torch.save(
                        {
                            "epoch": epoch,
                            "best_loss": best_loss,
                            "model_state_dict": best_state,
                            "optimizer_state_dict": optimizer.state_dict(),
                        },
                        checkpoint,
                    )
            else:
                waiting += 1

            if waiting >= self.patience:
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        history.update(
            {
                "best_epoch": best_epoch,
                "stopped_epoch": len(history["train_loss"]),
                "best_loss": best_loss,
                "checkpoint_path": str(checkpoint) if checkpoint is not None else None,
            }
        )
        return history

    def evaluate_loss(self, model, data_loader):
        if data_loader is None:
            raise ValueError("data_loader cannot be None.")
        model.to(self.device)
        model.eval()
        total_loss, total_samples = 0.0, 0
        with torch.no_grad():
            for features, targets in data_loader:
                features, targets = features.to(self.device), targets.to(self.device)
                predictions = model(features)
                if predictions.shape != targets.shape:
                    raise ValueError("Prediction and target shapes must match.")
                loss = self.criterion(predictions, targets)
                batch_size = features.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size
        if total_samples == 0:
            raise ValueError("Evaluation DataLoader is empty.")
        return total_loss / total_samples

    def load_checkpoint(self, model, checkpoint_path, optimizer=None):
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        model.to(self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return {"epoch": checkpoint["epoch"], "best_loss": checkpoint["best_loss"]}
