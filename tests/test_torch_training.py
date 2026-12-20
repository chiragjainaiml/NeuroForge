import pytest
import torch
from torch.utils.data import DataLoader

from data.torch_dataset import RegressionDataset
from models.torch_model import TorchRegressor
from training.torch_trainer import TorchTrainer
from training.torch_evaluator import TorchEvaluator


def make_data():
    x = torch.linspace(-2, 2, 100).unsqueeze(1)
    y = 3 * x + 2
    return RegressionDataset(x, y)


def test_tensor_autograd():
    x = torch.tensor(3.0, requires_grad=True)
    y = x ** 2
    y.backward()

    assert x.grad.item() == pytest.approx(6.0)


def test_dataset_length_and_shapes():
    dataset = make_data()

    x, y = dataset[0]

    assert len(dataset) == 100
    assert x.shape == (1,)
    assert y.shape == (1,)


def test_dataset_rejects_different_lengths():
    with pytest.raises(ValueError):
        RegressionDataset([1, 2, 3], [1, 2])


def test_model_output_shape():
    model = TorchRegressor(1, 16, 1)
    output = model(torch.randn(8, 1))

    assert output.shape == (8, 1)


def test_model_rejects_invalid_layer_size():
    with pytest.raises(ValueError):
        TorchRegressor(input_features=0)


def test_training_reduces_loss():
    torch.manual_seed(42)

    dataset = make_data()
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    model = TorchRegressor(1, 32, 1)
    evaluator = TorchEvaluator()

    initial_loss = evaluator.evaluate(model, loader)["loss"]

    trainer = TorchTrainer(learning_rate=0.02, patience=30)
    history = trainer.fit(model, loader, epochs=150)

    final_loss = evaluator.evaluate(model, loader)["loss"]

    assert len(history["train_loss"]) > 0
    assert final_loss < initial_loss
    assert final_loss < 0.1


def test_evaluation_returns_predictions():
    dataset = make_data()
    loader = DataLoader(dataset, batch_size=20)

    model = TorchRegressor(1, 16, 1)
    result = TorchEvaluator.evaluate(model, loader)

    assert "loss" in result
    assert result["predictions"].shape == (100, 1)
    assert result["targets"].shape == (100, 1)
    assert result["loss"] >= 0


def test_empty_evaluation_loader():
    model = TorchRegressor(1, 8, 1)
    loader = DataLoader(
        RegressionDataset([[1.0]], [[2.0]])
    )

    empty_loader = DataLoader(
        torch.utils.data.TensorDataset(
            torch.empty((0, 1)),
            torch.empty((0, 1))
        )
    )

    with pytest.raises(ValueError):
        TorchEvaluator.evaluate(model, empty_loader)


def test_invalid_trainer_settings():
    with pytest.raises(ValueError):
        TorchTrainer(learning_rate=0)

    with pytest.raises(ValueError):
        TorchTrainer(patience=0)