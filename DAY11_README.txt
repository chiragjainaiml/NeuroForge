NEUROFORGE - DAY 11 ADD-ON

WHAT THIS ADDS
1. Stronger AdvancedTorchTrainer with validation monitoring.
2. Early stopping and best-weight restoration.
3. Learning-rate scheduling and checkpoint saving/loading.
4. Optional weight decay and gradient clipping.
5. Regression metrics: MSE, MAE, RMSE and R2.
6. Automated Day 11 tests and a runnable demo.

INSTALL
Extract this ZIP into C:\NeuroForge and allow overwrite when prompted.
The two training modules are intentional replacements for the existing versions.
The existing AdvancedTorchRegressor model is kept unchanged.

VERIFY
python -m pytest tests\test_torch_advanced.py tests\test_day11_advanced_training.py -v
python -m experiments.day11_training_demo

After both commands pass, inspect:
git status --short
Then stage only:
git add training/advanced_torch_trainer.py training/advanced_torch_evaluator.py tests/test_day11_advanced_training.py experiments/day11_training_demo.py
Commit:
git commit -m "Complete Day 11 advanced training and validation"

Do not add ZIP backup files to Git.
