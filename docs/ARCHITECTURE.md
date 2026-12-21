# NeuroForge Architecture

## Main layers

### Core
Contains foundational neural-network components such as tensors,
automatic differentiation, layers, activations and loss functions.

### Data
Loads and validates CSV datasets and prepares PyTorch datasets.

### Preprocessing
Provides dataset splitting, missing-value imputation and feature scaling.

### Models
Contains custom neural-network and PyTorch regression model definitions.

### Optimizers
Contains optimization implementations such as SGD and Adam.

### Training
Contains training loops, evaluation utilities, classification metrics,
advanced regression metrics, model persistence and the integrated workflow.

### Experiments
Contains runnable examples demonstrating project functionality.

## End-to-end regression flow

CSV file
-> CSV loading and validation
-> Train/test split
-> Fit imputer and scaler on training data
-> Transform training and test data
-> Build PyTorch DataLoaders
-> Train regression model
-> Evaluate predictions
-> Save model state and metadata
-> Predict using preprocessed feature values

## Important implementation detail

The DatasetPipeline fits preprocessing objects on training data only.
This helps prevent test-data leakage during fitting.

The RegressionWorkflow.predict method expects feature values that have
already been transformed using the same preprocessing configuration.
