import torch
from torch import nn


class TorchEvaluator:
    """Evaluate a trained model without calculating gradients."""

    @staticmethod
    def evaluate(model, data_loader):
        model.eval()
        criterion = nn.MSELoss()

        total_loss = 0.0
        total_samples = 0
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for features, targets in data_loader:
                predictions = model(features)
                loss = criterion(predictions, targets)

                batch_size = features.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size

                all_predictions.append(predictions.cpu())
                all_targets.append(targets.cpu())

        if total_samples == 0:
            raise ValueError("Evaluation DataLoader is empty.")

        return {
            "loss": total_loss / total_samples,
            "predictions": torch.cat(all_predictions),
            "targets": torch.cat(all_targets)
        }