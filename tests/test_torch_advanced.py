import pytest
import torch
from torch.utils.data import DataLoader

from data.torch_dataset import RegressionDataset
from models.advanced_torch_model import AdvancedTorchRegressor
from training.advanced_torch_trainer import AdvancedTorchTrainer
from training.advanced_torch_evaluator import AdvancedTorchEvaluator


def make_loader():
    x = torch.linspace(-3, 3, 120).unsqueeze(1)
    y = 3 * x + 2
    dataset = RegressionDataset(x, y)
    return DataLoader(dataset, batch_size=20, shuffle=True)


def test_advanced_model_output_shape():
    model = AdvancedTorchRegressor()
    output = model(torch.randn(10, 1))

    assert output.shape == (10, 1)


def test_dropout_and_batchnorm_layers_exist():
    model = AdvancedTorchRegressor()

    assert any(
        isinstance(layer, torch.nn.Dropout)
        for layer in model.modules()
    )
    assert any(
        isinstance(layer, torch.nn.BatchNorm1d)
        for layer in model.modules()
    )


def test_invalid_dropout_rate():
    with pytest.raises(ValueError):
        AdvancedTorchRegressor(dropout_rate=1.0)


def test_invalid_trainer_settings():
    with pytest.raises(ValueError):
        AdvancedTorchTrainer(learning_rate=0)

    with pytest.raises(ValueError):
        AdvancedTorchTrainer(patience=0)


def test_training_creates_checkpoint(tmp_path):
    torch.manual_seed(42)

    loader = make_loader()
    model = AdvancedTorchRegressor(dropout_rate=0.1)

    checkpoint = tmp_path / "best_model.pt"

    trainer = AdvancedTorchTrainer(
        learning_rate=0.01,
        patience=15
    )

    history = trainer.fit(
        model,
        loader,
        epochs=60,
        checkpoint_path=checkpoint
    )

    assert checkpoint.exists()
    assert history["best_epoch"] >= 1
    assert history["best_loss"] >= 0
    assert len(history["learning_rate"]) > 0


def test_checkpoint_can_be_loaded(tmp_path):
    torch.manual_seed(42)

    loader = make_loader()
    model = AdvancedTorchRegressor(dropout_rate=0.0)

    trainer = AdvancedTorchTrainer()
    checkpoint = tmp_path / "model.pt"

    trainer.fit(
        model,
        loader,
        epochs=30,
        checkpoint_path=checkpoint
    )

    model.eval()
    sample = torch.tensor([[1.5]])

    with torch.no_grad():
        original_prediction = model(sample).cpu()

    new_model = AdvancedTorchRegressor(dropout_rate=0.0)
    info = trainer.load_checkpoint(new_model, checkpoint)

    new_model.eval()
    with torch.no_grad():
        restored_prediction = new_model(sample).cpu()

    assert torch.allclose(
        original_prediction,
        restored_prediction
    )
    assert info["epoch"] >= 1


def test_evaluator_returns_mse_and_mae():
    loader = make_loader()
    model = AdvancedTorchRegressor()

    result = AdvancedTorchEvaluator.evaluate(model, loader)

    assert result["mse"] >= 0
    assert result["mae"] >= 0
    assert result["predictions"].shape == (120, 1)
    assert result["targets"].shape == (120, 1)


def test_empty_evaluation_loader():
    model = AdvancedTorchRegressor()

    empty_dataset = torch.utils.data.TensorDataset(
        torch.empty((0, 1)),
        torch.empty((0, 1))
    )
    loader = DataLoader(empty_dataset)

    with pytest.raises(ValueError):
        AdvancedTorchEvaluator.evaluate(model, loader)


def test_cpu_device():
    trainer = AdvancedTorchTrainer(device="cpu")

    assert trainer.device.type == "cpu"


def test_cuda_unavailable_is_handled():
    if not torch.cuda.is_available():
        with pytest.raises(ValueError):
            AdvancedTorchTrainer(device="cuda")