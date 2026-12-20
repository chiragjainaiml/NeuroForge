"""Run the NeuroForge Day 11 advanced training and validation demo."""

import torch
from torch.utils.data import DataLoader, TensorDataset

from models.advanced_torch_model import AdvancedTorchRegressor
from training.advanced_torch_trainer import AdvancedTorchTrainer
from training.advanced_torch_evaluator import AdvancedTorchEvaluator


def main():
    torch.manual_seed(11)
    x = torch.linspace(-5, 5, 160).reshape(-1, 1)
    y = 3.0 * x + 2.0 + 0.15 * torch.randn_like(x)
    train_loader = DataLoader(TensorDataset(x[:128], y[:128]), batch_size=16, shuffle=True)
    val_loader = DataLoader(TensorDataset(x[128:], y[128:]), batch_size=8)

    model = AdvancedTorchRegressor(input_features=1, hidden_features=32, dropout_rate=0.1)
    trainer = AdvancedTorchTrainer(
        learning_rate=0.01, patience=12, scheduler_patience=4,
        weight_decay=1e-5, gradient_clip_norm=1.0,
    )
    history = trainer.fit(
        model, train_loader, val_loader, epochs=100,
        checkpoint_path="outputs/day11_best_model.pt",
    )
    metrics = AdvancedTorchEvaluator.evaluate(model, val_loader)

    print("========== NEUROFORGE DAY 11 ==========")
    print("Advanced training completed successfully.")
    print(f"Epochs completed: {history['stopped_epoch']}")
    print(f"Best epoch: {history['best_epoch']}")
    print(f"Best validation loss: {history['best_loss']:.6f}")
    print(f"Validation MSE: {metrics['mse']:.6f}")
    print(f"Validation MAE: {metrics['mae']:.6f}")
    print(f"Validation RMSE: {metrics['rmse']:.6f}")
    print(f"Validation R2: {metrics['r2']:.6f}")
    print(f"Checkpoint: {history['checkpoint_path']}")
    print("=======================================")


if __name__ == "__main__":
    main()
