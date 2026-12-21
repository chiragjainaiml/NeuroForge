NEUROFORGE DAY 10 ADD-ON

Files:
- data/pipeline.py
- tests/test_dataset_pipeline.py
- experiments/day10_pipeline_demo.py

Copy these three folders/files into the existing C:\NeuroForge project,
merging folders and keeping all existing files.

Run:
python -m pytest tests -v
python -m experiments.day10_pipeline_demo

The pipeline is for numeric CSV regression datasets. It fits the imputer
and scaler on training data only to avoid data leakage.
