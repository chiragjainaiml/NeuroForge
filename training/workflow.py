"""End-to-end regression workflow for NeuroForge."""

from pathlib import Path

import numpy as np
import torch

from models.torch_model import TorchRegressor
from training.advanced_torch_trainer import AdvancedTorchTrainer
from training.advanced_torch_evaluator import AdvancedTorchEvaluator
from training.model_io import save_model, predict


class RegressionWorkflow:
    """Connect dataset preparation, training, evaluation and inference."""

    def __init__(self, pipeline, model=None, trainer=None):
        if pipeline is None:
            raise ValueError("pipeline is required.")

        self.pipeline = pipeline
        self.model = model
        self.trainer = trainer or AdvancedTorchTrainer()
        self.prepared_data = None
        self.history = None
        self.metrics = None
        self.model_path = None

    def run(
        self,
        epochs=100,
        model_path="outputs/day14_integrated_model.pt",
        checkpoint_path="outputs/day14_best_checkpoint.pt",
    ):
        """Prepare data, train, evaluate and save the best model."""
        data = self.pipeline.prepare()
        feature_count = len(data["feature_names"])

        if self.model is None:
            self.model = TorchRegressor(
                input_features=feature_count,
                hidden_features=32,
                output_features=1,
            )

        if not isinstance(self.model, torch.nn.Module):
            raise TypeError("model must be a torch.nn.Module.")

        self.prepared_data = data

        self.history = self.trainer.fit(
            self.model,
            data["train_loader"],
            val_loader=data["test_loader"],
            epochs=epochs,
            checkpoint_path=checkpoint_path,
        )

        self.metrics = AdvancedTorchEvaluator.evaluate(
            self.model,
            data["test_loader"],
            device=self.trainer.device,
        )

        self.model_path = save_model(
            self.model,
            model_path,
            metadata={
                "project": "NeuroForge",
                "day": 14,
                "feature_names": data["feature_names"],
                "target_column": self.pipeline.target_column,
                "metrics": {
                    "mse": self.metrics["mse"],
                    "mae": self.metrics["mae"],
                    "rmse": self.metrics["rmse"],
                    "r2": self.metrics["r2"],
                },
            },
        )

        return {
            "summary": data["summary"],
            "history": self.history,
            "metrics": self.metrics,
            "model_path": self.model_path,
            "checkpoint_path": self.history["checkpoint_path"],
        }

    def predict(self, features):
        """Predict from already-preprocessed/scaled feature values."""
        if self.model is None or self.prepared_data is None:
            raise RuntimeError("Call run() before predict().")

        values = np.asarray(features, dtype=np.float32)

        if values.ndim == 1:
            values = values.reshape(1, -1)

        expected_features = len(self.prepared_data["feature_names"])

        if values.ndim != 2 or values.shape[1] != expected_features:
            raise ValueError(
                f"Expected input with {expected_features} features."
            )

        return predict(self.model, torch.as_tensor(values))


def run_regression_workflow(
    csv_path,
    target_column,
    epochs=100,
    learning_rate=0.01,
    batch_size=32,
    model_path="outputs/day14_integrated_model.pt",
):
    """Convenience function to execute the complete CSV workflow."""
    from data.pipeline import DatasetPipeline

    pipeline = DatasetPipeline(
        file_path=csv_path,
        target_column=target_column,
        batch_size=batch_size,
    )

    trainer = AdvancedTorchTrainer(learning_rate=learning_rate)

    workflow = RegressionWorkflow(
        pipeline=pipeline,
        trainer=trainer,
    )

    result = workflow.run(
        epochs=epochs,
        model_path=model_path,
    )

    return workflow, result
