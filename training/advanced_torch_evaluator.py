import torch


class AdvancedTorchEvaluator:
    """Evaluate predictions and calculate regression metrics."""

    @staticmethod
    def evaluate(model, data_loader, device=None):
        if device is None:
            device = next(model.parameters()).device

        device = torch.device(device)
        model.to(device)
        model.eval()

        predictions_list = []
        targets_list = []

        with torch.no_grad():
            for features, targets in data_loader:
                features = features.to(device)
                predictions = model(features)

                predictions_list.append(predictions.cpu())
                targets_list.append(targets.cpu())

        if not predictions_list:
            raise ValueError("Evaluation DataLoader is empty.")

        predictions = torch.cat(predictions_list)
        targets = torch.cat(targets_list)

        mse = torch.mean((predictions - targets) ** 2).item()
        mae = torch.mean(torch.abs(predictions - targets)).item()

        return {
            "mse": mse,
            "mae": mae,
            "predictions": predictions,
            "targets": targets
        }