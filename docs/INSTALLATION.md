# Installation and Usage

## 1. Create environment

```powershell
cd C:\NeuroForge
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 2. Install requirements

```powershell
python -m pip install -r requirements.txt
```

## 3. Run basic demo

```powershell
python main.py
```

## 4. Run integrated regression demo

```powershell
python -m experiments.day14_workflow_demo
```

## 5. Run tests

```powershell
python -m pytest -q
```

## Troubleshooting

If `pytest` or PyTorch cannot be imported, confirm that the project
virtual environment is activated.

Use module execution for experiments that import project-root packages:

```powershell
python -m experiments.day14_workflow_demo
```

Running the experiment file directly may not place the project root
on Python's import path.
