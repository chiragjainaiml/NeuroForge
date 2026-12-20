"""Regression evaluation metrics for PyTorch models."""

import torch


class AdvancedTorchEvaluator:
    @staticmethod
    def evaluate(model, data_loader, device=None):
        if device is None:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                device = "cpu"
        device = torch.device(device)
        model.to(device)
        model.eval()
        predictions_list, targets_list = [], []

        with torch.no_grad():
            for features, targets in data_loader:
                predictions = model(features.to(device))
                if predictions.shape != targets.shape:
                    raise ValueError("Prediction and target shapes must match.")
                predictions_list.append(predictions.detach().cpu())
                targets_list.append(targets.detach().cpu())

        if not predictions_list:
            raise ValueError("Evaluation DataLoader is empty.")

        predictions = torch.cat(predictions_list, dim=0)
        targets = torch.cat(targets_list, dim=0)
        errors = predictions - targets
        mse = torch.mean(errors.square()).item()
        mae = torch.mean(errors.abs()).item()
        rmse = mse ** 0.5
        residual_sum = torch.sum(errors.square())
        total_sum = torch.sum((targets - torch.mean(targets, dim=0, keepdim=True)).square())
        # R² is defined as 0 when the target is constant (rather than NaN/Inf).
        r2 = (1.0 - residual_sum / total_sum).item() if total_sum.item() > 0 else 0.0

        return {
            "mse": mse,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "predictions": predictions,
            "targets": targets,
        }
