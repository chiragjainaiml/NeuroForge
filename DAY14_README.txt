# NeuroForge Day 14 - Integration and Optimization

## Features
- Integrated CSV dataset preparation.
- Integrated PyTorch regression model training.
- Validation-based early stopping and checkpoint saving.
- Regression evaluation: MSE, MAE, RMSE and R2.
- Model persistence with metadata.
- Batch prediction using preprocessed feature values.
- Integration tests and an end-to-end demonstration.

## Run tests
python -m pytest tests/test_day14_workflow.py -v

## Run demonstration
python experiments/day14_workflow_demo.py

## Prediction input
RegressionWorkflow.predict() expects already-preprocessed/scaled feature
values in the same feature order as the CSV dataset.
