import numpy as np

from core.tensor import Tensor
from models.neural_network import NeuralNetwork
from optimizers.adam import Adam
from training.trainer import Trainer
from training.evaluator import evaluate


# Create dataset
x = np.linspace(-2, 2, 100).reshape(-1, 1)
y = 3 * x + 2

# Build model
model = NeuralNetwork()
model.add_dense(1, 1, seed=42)

# Create optimizer and trainer
optimizer = Adam(learning_rate=0.05)
trainer = Trainer(model, optimizer)

# Initial evaluation
initial = evaluate(model, x, y)

print("NEUROFORGE TRAINING STUDIO")
print("-" * 35)
print(f"Initial Loss: {initial['loss']:.6f}")

# Train model
history = trainer.fit(
    x,
    y,
    epochs=200,
    batch_size=20,
    shuffle=True,
    seed=42,
)

# Final evaluation
result = evaluate(model, x, y)

print(f"Final Loss: {result['loss']:.6f}")
print(f"Epochs: {len(history['loss'])}")

# Test prediction
test_input = np.array([[5.0]])
prediction = model.forward(Tensor(test_input)).data

print("-" * 35)
print("Input: 5")
print(f"Predicted Output: {prediction[0][0]:.4f}")
print("Expected Output: 17")
print(f"Loss Reduced: {result['loss'] < initial['loss']}")