import numpy as np

from models.neural_network import NeuralNetwork
from optimizers.adam import Adam
from training.trainer import Trainer
from training.evaluator import evaluate


print("\nNEUROFORGE DAY 6")
print("=" * 40)

# Dataset
x = np.linspace(-2, 2, 200).reshape(-1, 1)
y = 3 * x + 2

# Model
model = NeuralNetwork()
model.add_dense(1, 1, seed=42)

# Trainer
trainer = Trainer(
    model,
    Adam(learning_rate=0.05)
)

# Training
history = trainer.fit(
    x,
    y,
    epochs=200,
    batch_size=20,
    validation_split=0.2,
    patience=20,
    min_delta=0.000001,
    checkpoint_path="outputs/day6_best_model.npz"
)

# Evaluation
result = evaluate(model, x, y)

print("Training Loss:", history["loss"][-1])
print("Validation Loss:", history["val_loss"][-1])
print("Best Epoch:", history["best_epoch"])
print("Stopped Epoch:", history["stopped_epoch"])
print("Final Evaluation Loss:", result["loss"])
print("Checkpoint Saved: outputs/day6_best_model.npz")

print("\nPrediction Test:")

sample = np.array([[5.0]])
prediction = model.forward(sample).data

print("Input: 5")
print("Expected: 17")
print("Predicted:", prediction[0, 0])

print("\nDAY 6 DEMO FINISHED")