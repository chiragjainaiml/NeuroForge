import torch
from torch.utils.data import DataLoader, random_split

from data.torch_dataset import RegressionDataset
from models.torch_model import TorchRegressor
from training.torch_trainer import TorchTrainer
from training.torch_evaluator import TorchEvaluator


def main():
    torch.manual_seed(42)

    # Learn the relationship: y = 3x + 2
    features = torch.linspace(-5, 5, 200).unsqueeze(1)
    targets = 3 * features + 2

    dataset = RegressionDataset(features, targets)

    train_size = 160
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=16, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=16, shuffle=False
    )

    model = TorchRegressor(
        input_features=1,
        hidden_features=32,
        output_features=1
    )

    trainer = TorchTrainer(learning_rate=0.01, patience=20)

    history = trainer.fit(
        model,
        train_loader,
        val_loader,
        epochs=200
    )

    result = TorchEvaluator.evaluate(model, val_loader)

    test_input = torch.tensor([[5.0]])
    model.eval()

    with torch.no_grad():
        prediction = model(test_input).item()

    print("\n========== NEUROFORGE DAY 7 ==========")
    print(f"Training epochs: {len(history['train_loss'])}")
    print(f"Final training loss: {history['train_loss'][-1]:.6f}")
    print(f"Final validation loss: {history['val_loss'][-1]:.6f}")
    print(f"Evaluation loss: {result['loss']:.6f}")
    print(f"Prediction for x=5: {prediction:.4f}")
    print("Expected value: 17.0000")
    print("======================================")


if __name__ == "__main__":
    main()