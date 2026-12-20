import numpy as np
import pytest

from models.neural_network import NeuralNetwork
from optimizers.adam import Adam
from training.trainer import Trainer
from training.evaluator import evaluate


def create_model():
    model = NeuralNetwork()
    model.add_dense(1, 1, seed=42)
    return model


def create_data():
    x = np.linspace(-2, 2, 100).reshape(-1, 1)
    y = 3 * x + 2
    return x, y


def test_training_reduces_loss():
    x, y = create_data()
    model = create_model()
    trainer = Trainer(model, Adam(learning_rate=0.05))

    initial_loss = evaluate(model, x, y)["loss"]
    trainer.fit(x, y, epochs=200, batch_size=20, seed=42)
    final_loss = evaluate(model, x, y)["loss"]

    assert final_loss < initial_loss


def test_history_contains_each_epoch():
    x, y = create_data()
    trainer = Trainer(create_model(), Adam(learning_rate=0.05))

    history = trainer.fit(x, y, epochs=5)

    assert len(history["loss"]) == 5


def test_validation_split():
    x, y = create_data()
    trainer = Trainer(create_model(), Adam(learning_rate=0.05))

    history = trainer.fit(
        x, y,
        epochs=10,
        validation_split=0.2
    )

    assert len(history["loss"]) == 10
    assert len(history["val_loss"]) == 10


def test_validation_data():
    x, y = create_data()
    model = create_model()
    trainer = Trainer(model, Adam(learning_rate=0.05))

    history = trainer.fit(
        x[:80], y[:80],
        epochs=5,
        validation_data=(x[80:], y[80:])
    )

    assert len(history["val_loss"]) == 5


def test_early_stopping():
    x, y = create_data()
    trainer = Trainer(create_model(), Adam(learning_rate=0.05))

    history = trainer.fit(
        x, y,
        epochs=50,
        validation_split=0.2,
        patience=2,
        min_delta=1e9
    )

    assert history["stopped_epoch"] is not None
    assert history["stopped_epoch"] < 50


def test_checkpoint_save_and_load(tmp_path):
    x, y = create_data()
    model = create_model()
    trainer = Trainer(model, Adam(learning_rate=0.05))

    checkpoint = tmp_path / "best_model.npz"

    trainer.fit(
        x, y,
        epochs=20,
        validation_split=0.2,
        checkpoint_path=checkpoint
    )

    assert checkpoint.exists()

    saved_weights = model.layers[0].weights.data.copy()

    model.layers[0].weights.data.fill(0)

    trainer.load_checkpoint(checkpoint)

    assert np.allclose(
        model.layers[0].weights.data,
        saved_weights
    )


def test_invalid_epoch_count():
    x, y = create_data()
    trainer = Trainer(create_model(), Adam(learning_rate=0.01))

    with pytest.raises(ValueError):
        trainer.fit(x, y, epochs=0)


def test_invalid_batch_size():
    x, y = create_data()
    trainer = Trainer(create_model(), Adam(learning_rate=0.01))

    with pytest.raises(ValueError):
        trainer.fit(x, y, epochs=2, batch_size=0)


def test_early_stopping_requires_validation():
    x, y = create_data()
    trainer = Trainer(create_model(), Adam(learning_rate=0.01))

    with pytest.raises(ValueError):
        trainer.fit(x, y, epochs=10, patience=3)


def test_invalid_validation_split():
    x, y = create_data()
    trainer = Trainer(create_model(), Adam(learning_rate=0.01))

    with pytest.raises(ValueError):
        trainer.fit(x, y, validation_split=1.0)