import torch
from torch import nn


class AdvancedTorchRegressor(nn.Module):
    """Regression model with BatchNorm and Dropout."""

    def __init__(
        self,
        input_features=1,
        hidden_features=32,
        output_features=1,
        dropout_rate=0.2
    ):
        super().__init__()

        if min(input_features, hidden_features, output_features) < 1:
            raise ValueError("Layer sizes must be positive.")

        if not 0 <= dropout_rate < 1:
            raise ValueError("Dropout rate must be between 0 and 1.")

        self.network = nn.Sequential(
            nn.Linear(input_features, hidden_features),
            nn.BatchNorm1d(hidden_features),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_features, hidden_features),
            nn.BatchNorm1d(hidden_features),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_features, output_features)
        )

    def forward(self, x):
        return self.network(x)