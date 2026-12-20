import torch
from torch.utils.data import Dataset


class RegressionDataset(Dataset):
    """Simple PyTorch dataset for regression."""

    def __init__(self, features, targets):
        self.features = torch.as_tensor(
            features, dtype=torch.float32
        )
        self.targets = torch.as_tensor(
            targets, dtype=torch.float32
        )

        if self.features.ndim == 1:
            self.features = self.features.unsqueeze(1)

        if self.targets.ndim == 1:
            self.targets = self.targets.unsqueeze(1)

        if self.features.ndim != 2 or self.targets.ndim != 2:
            raise ValueError("Features and targets must be 1D or 2D.")

        if len(self.features) == 0:
            raise ValueError("Dataset cannot be empty.")

        if len(self.features) != len(self.targets):
            raise ValueError("Features and targets must have equal length.")

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.targets[index]