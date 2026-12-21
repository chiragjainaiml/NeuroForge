"""Integration tests for the Day 14 regression workflow."""

import numpy as np
import pandas as pd
import pytest

from data.pipeline import DatasetPipeline
from training.workflow import RegressionWorkflow


def make_csv(path):
    rng = np.random.default_rng(42)
    x1 = rng.uniform(0, 10, 80)
    x2 = rng.uniform(0, 5, 80)
    target = 3 * x1 + 2 * x2 + 1

    pd.DataFrame({
        "feature_one": x1,
        "feature_two": x2,
        "target": target,
    }).to_csv(path, index=False)


def test_complete_regression_workflow(tmp_path):
    csv_path = tmp_path / "sample.csv"
    model_path = tmp_path / "model.pt"
    checkpoint_path = tmp_path / "checkpoint.pt"

    make_csv(csv_path)

    pipeline = DatasetPipeline(
        file_path=csv_path,
        target_column="target",
        batch_size=16,
        random_state=42,
    )

    workflow = RegressionWorkflow(pipeline=pipeline)

    result = workflow.run(
        epochs=8,
        model_path=model_path,
        checkpoint_path=checkpoint_path,
    )

    assert result["summary"]["total_samples"] == 80
    assert result["summary"]["total_features"] == 2
    assert len(result["history"]["train_loss"]) >= 1

    for metric in ("mse", "mae", "rmse", "r2"):
        assert np.isfinite(result["metrics"][metric])

    assert model_path.is_file()
    assert checkpoint_path.is_file()

    predictions = workflow.predict([[2.0, 3.0], [4.0, 1.0]])

    assert predictions.shape == (2, 1)
    assert predictions.device.type == "cpu"
    assert predictions.requires_grad is False


def test_predict_before_training_raises_error(tmp_path):
    csv_path = tmp_path / "sample.csv"
    make_csv(csv_path)

    pipeline = DatasetPipeline(
        file_path=csv_path,
        target_column="target",
    )

    workflow = RegressionWorkflow(pipeline=pipeline)

    with pytest.raises(RuntimeError):
        workflow.predict([[1.0, 2.0]])


def test_predict_rejects_wrong_feature_count(tmp_path):
    csv_path = tmp_path / "sample.csv"
    make_csv(csv_path)

    pipeline = DatasetPipeline(
        file_path=csv_path,
        target_column="target",
        batch_size=16,
    )

    workflow = RegressionWorkflow(pipeline=pipeline)
    workflow.run(
        epochs=2,
        model_path=tmp_path / "model.pt",
        checkpoint_path=tmp_path / "checkpoint.pt",
    )

    with pytest.raises(ValueError):
        workflow.predict([[1.0, 2.0, 3.0]])
