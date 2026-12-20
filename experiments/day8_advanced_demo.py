import torch
from torch.utils.data import DataLoader, random_split

from data.torch_dataset import RegressionDataset
from models.advanced_torch_model import AdvancedTorchRegressor
from training.advanced_torch_trainer import AdvancedTorchTrainer
from training.advanced_torch_evaluator import AdvancedTorchEvaluator


def main():
    torch.manual_seed(42)

    x = torch.linspace(-5, 5, 300).unsqueeze(1)
    y = 3 * x + 2

    dataset = RegressionDataset(x, y)

    train_size = 240
    val_size = len(dataset) - train_size

    train_data, val_data = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_data, batch_size=24, shuffle=True
    )
    val_loader = DataLoader(
        val_data, batch_size=24, shuffle=False
    )

    model = AdvancedTorchRegressor(
        input_features=1,
        hidden_features=32,
        output_features=1,
        dropout_rate=0.1
    )

    trainer = AdvancedTorchTrainer(
        learning_rate=0.01,
        patience=30,
        scheduler_patience=5
    )

    history = trainer.fit(
        model,
        train_loader,
        val_loader,
        epochs=200
    )

    metrics = AdvancedTorchEvaluator.evaluate(
        model, val_loader, trainer.device
    )

    sample = torch.tensor([[5.0]], device=trainer.device)

    model.eval()
    with torch.no_grad():
        prediction = model(sample).item()

    print("\n========== NEUROFORGE DAY 8 ==========")
    print(f"Device: {trainer.device}")
    print(f"Epochs completed: {history['stopped_epoch']}")
    print(f"Best epoch: {history['best_epoch']}")
    print(f"Best validation loss: {history['best_loss']:.6f}")
    print(f"Evaluation MSE: {metrics['mse']:.6f}")
    print(f"Evaluation MAE: {metrics['mae']:.6f}")
    print(f"Prediction for x=5: {prediction:.4f}")
    print(f"Expected value: 17.0000")
    print(f"Checkpoint: {history['checkpoint_path']}")

    # Load the saved best model into a fresh model.
    restored_model = AdvancedTorchRegressor()
    checkpoint_info = trainer.load_checkpoint(
        restored_model,
        history["checkpoint_path"]
    )

    restored_model.eval()
    with torch.no_grad():
        restored_prediction = restored_model(sample).item()

    print(f"Restored model prediction: {restored_prediction:.4f}")
    print(f"Restored checkpoint epoch: {checkpoint_info['epoch']}")
    print("======================================")


if __name__ == "__main__":
    main()