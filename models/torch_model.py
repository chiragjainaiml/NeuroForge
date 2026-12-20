import torch
from torch import nn


class TorchRegressor(nn.Module):
    """A small fully connected neural network for regression."""

    def __init__(self, input_features=1, hidden_features=32,
                 output_features=1):
        super().__init__()

        if input_features < 1 or hidden_features < 1 or output_features < 1:
            raise ValueError("All layer sizes must be positive.")

        self.network = nn.Sequential(
            nn.Linear(input_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, output_features)
        )

    def forward(self, x):
        return self.network(x)