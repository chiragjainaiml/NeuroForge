import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from models.advanced_torch_model import AdvancedTorchRegressor
from training.advanced_torch_trainer import AdvancedTorchTrainer
from training.advanced_torch_evaluator import AdvancedTorchEvaluator


def make_loaders():
    torch.manual_seed(11)
    x = torch.linspace(-3, 3, 120).reshape(-1, 1)
    y = 2.5 * x + 1.2
    train = TensorDataset(x[:96], y[:96])
    val = TensorDataset(x[96:], y[96:])
    return DataLoader(train, batch_size=16, shuffle=True), DataLoader(val, batch_size=8)


def test_training_tracks_train_and_validation_and_saves_checkpoint(tmp_path):
    train_loader, val_loader = make_loaders()
    model = AdvancedTorchRegressor(dropout_rate=0.1)
    path = tmp_path / "best.pt"
    history = AdvancedTorchTrainer(patience=8).fit(
        model, train_loader, val_loader, epochs=20, checkpoint_path=path
    )
    assert path.exists()
    assert len(history["train_loss"]) == len(history["val_loss"])
    assert history["best_epoch"] >= 1
    assert history["best_loss"] == min(history["val_loss"])


def test_gradient_clipping_and_weight_decay_are_accepted():
    trainer = AdvancedTorchTrainer(weight_decay=1e-4, gradient_clip_norm=1.0)
    train_loader, val_loader = make_loaders()
    history = trainer.fit(AdvancedTorchRegressor(), train_loader, val_loader, epochs=2, checkpoint_path=None)
    assert len(history["train_loss"]) == 2
    assert history["checkpoint_path"] is None


def test_invalid_training_settings():
    with pytest.raises(ValueError):
        AdvancedTorchTrainer(weight_decay=-1)
    with pytest.raises(ValueError):
        AdvancedTorchTrainer(gradient_clip_norm=0)
    with pytest.raises(ValueError):
        AdvancedTorchTrainer().fit(AdvancedTorchRegressor(), *make_loaders()[:1], epochs=0)


def test_evaluator_returns_full_regression_metrics():
    x = torch.arange(1, 9, dtype=torch.float32).reshape(-1, 1)
    y = 2 * x
    loader = DataLoader(TensorDataset(x, y), batch_size=4)
    model = torch.nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(2)
        model.bias.zero_()
    result = AdvancedTorchEvaluator.evaluate(model, loader)
    assert result["mse"] == pytest.approx(0.0)
    assert result["mae"] == pytest.approx(0.0)
    assert result["rmse"] == pytest.approx(0.0)
    assert result["r2"] == pytest.approx(1.0)


def test_evaluator_constant_target_has_finite_r2():
    x = torch.ones(4, 1)
    y = torch.ones(4, 1)
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    model = torch.nn.Linear(1, 1)
    result = AdvancedTorchEvaluator.evaluate(model, loader)
    assert result["r2"] == 0.0


def test_evaluator_rejects_empty_loader():
    model = torch.nn.Linear(1, 1)
    loader = DataLoader(TensorDataset(torch.empty(0, 1), torch.empty(0, 1)))
    with pytest.raises(ValueError, match="empty"):
        AdvancedTorchEvaluator.evaluate(model, loader)
