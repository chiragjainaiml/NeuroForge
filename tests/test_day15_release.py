"""Day 15 release tests."""

import importlib


def test_public_project_modules_import():
    modules = [
        "core.tensor",
        "core.layers",
        "data.pipeline",
        "models.neural_network",
        "models.torch_model",
        "optimizers.sgd",
        "optimizers.adam",
        "preprocessing.feature_scaler",
        "training.workflow",
        "training.model_io",
        "training.classification_metrics",
    ]

    for module_name in modules:
        assert importlib.import_module(module_name) is not None


def test_release_documentation_exists():
    from pathlib import Path

    for filename in (
        "README.md",
        "docs/ARCHITECTURE.md",
        "docs/INSTALLATION.md",
        "docs/PORTFOLIO.md",
    ):
        assert Path(filename).is_file()


def test_integrated_workflow_api_exists():
    from training.workflow import RegressionWorkflow, run_regression_workflow

    assert callable(RegressionWorkflow)
    assert callable(run_regression_workflow)
