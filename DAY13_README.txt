NEUROFORGE — DAY 13 ADD-ON
==========================

FEATURES
--------
- Save PyTorch model weights and metadata.
- Load weights into a freshly-created model architecture.
- Single-input and batch inference.
- DataLoader-style batch inference.
- CPU/GPU device validation.
- Safe state-dict checkpoint format (no pickled model objects).
- Automated tests and a runnable demo.

IMPORTANT
---------
The architecture is intentionally recreated by the caller. This avoids
loading arbitrary Python objects from a checkpoint. The model passed to
load_model() must have the same architecture as the model used for saving.

INSTALL / APPLY
---------------
1. Extract this ZIP into C:\\NeuroForge.
2. Allow files to merge. No existing source file is replaced.
3. Open PowerShell in C:\\NeuroForge.
4. Activate environment:
   .\\.venv\\Scripts\\Activate.ps1
5. Run focused tests:
   python -m pytest tests\\test_day13_model_io.py -v
6. Run the demo:
   python experiments\\day13_model_io_demo.py
7. Run full suite:
   python -m pytest -q

API
---
from training.model_io import save_model, load_model, predict, predict_batches

save_model(model, "outputs/model.pt", metadata={"version": 1})
restored_model = load_model(new_model_with_same_architecture, "outputs/model.pt")
prediction = predict(restored_model, [[1.0, 2.0]])
batch_predictions = predict_batches(restored_model, [batch1, batch2])

NOTES
-----
- Model weights are saved in a state_dict checkpoint.
- Metadata must be a dictionary.
- Inference uses eval mode and torch.inference_mode().
- Predictions are returned as detached CPU tensors.
