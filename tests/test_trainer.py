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