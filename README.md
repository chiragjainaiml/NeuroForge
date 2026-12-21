# NeuroForge

**A modular Python AI/ML framework and model experimentation project.**

NeuroForge brings together neural-network fundamentals, dataset preparation,
PyTorch training, model evaluation, checkpointing, persistence and inference
in one local project.

## Features

### Neural network fundamentals
- Tensor operations and automatic differentiation
- Dense layers and activation functions
- Loss functions and gradient checking
- SGD and Adam optimizers
- Neural-network training utilities

### Data preparation
- CSV dataset loading and validation
- Train/test splitting
- Missing-value imputation
- Feature scaling
- PyTorch regression datasets and DataLoaders

### PyTorch training and evaluation
- Regression models
- Advanced training with validation
- Early stopping and best-weight restoration
- Learning-rate scheduling
- Weight decay and gradient clipping
- MSE, MAE, RMSE and R² evaluation

### Model management
- State-dictionary model saving and loading
- Checkpoint support
- Single-input and batch inference
- Model metadata

### End-to-end workflow
The `RegressionWorkflow` integrates:
1. CSV preparation
2. Model construction
3. Training
4. Evaluation
5. Model saving
6. Prediction on preprocessed feature values

## Requirements

- Python 3.11 recommended
- NumPy
- pandas
- PyTorch
- pytest for tests

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Setup on Windows

```powershell
cd C:\NeuroForge
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the basic neural-network demo

```powershell
python main.py
```

## Run the Day 14 end-to-end workflow demo

Run it as a module from the project root:

```powershell
python -m experiments.day14_workflow_demo
```

The demo creates a sample CSV, prepares data, trains a regression model,
evaluates it and saves a model and checkpoint under `outputs`.

## Run tests

```powershell
python -m pytest -q
```

Run a focused test module:

```powershell
python -m pytest tests/test_day14_workflow.py -v
```

## Use the integrated workflow

```python
from training.workflow import run_regression_workflow

workflow, result = run_regression_workflow(
    csv_path="data/your_dataset.csv",
    target_column="target",
    epochs=100,
    learning_rate=0.01,
    batch_size=32,
)

print(result["metrics"])

# Input values must follow the original CSV feature order
# and must already be imputed and scaled using the fitted pipeline.
prediction = workflow.predict([[0.5, 1.2]])
print(prediction)
```

`workflow.predict()` expects preprocessed/scaled feature values. It does not
automatically transform raw input values using the fitted imputer and scaler.

## Project structure

```text
NeuroForge/
├── core/             # Neural-network fundamentals
├── data/             # CSV loading, validation and dataset pipeline
├── models/           # Neural-network and PyTorch models
├── optimizers/       # SGD and Adam
├── preprocessing/    # Imputation, scaling and splitting
├── training/         # Trainers, evaluators, model I/O and workflow
├── tests/            # Automated tests
├── experiments/      # Demonstrations and experiments
├── dashboard/        # Dashboard module directory
├── outputs/          # Generated models and checkpoints
├── docs/             # Project documentation
├── scripts/          # Release verification
├── main.py
└── requirements.txt
```

## Current scope and limitations

- The verified end-to-end workflow is for regression.
- The project includes classification evaluation utilities.
- The dashboard directory exists, but a completed interactive web dashboard
  is not part of this verified MVP.
- The workflow currently expects preprocessed feature values for prediction.
- CUDA is optional; CPU execution is supported.
- Demo metrics are measured on generated demonstration data and do not
  represent guaranteed real-world model performance.

## Tests and reproducibility

Run the complete test suite locally before publishing changes. Results depend
on the installed dependency versions and runtime environment.

## License

No license has been selected yet. Add a license before permitting others
to reuse or redistribute this project.
