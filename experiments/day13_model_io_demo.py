"""Day 13 demo: train-independent save/load and inference workflow."""
from pathlib import Path
import sys

# Ensure the project root is importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn

from training.model_io import load_model, predict, predict_batches, save_model


def main():
    torch.manual_seed(13)
    model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))
    model.eval()

    sample = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    original = predict(model, sample)

    path = Path("outputs/day13_model.pt")
    save_model(model, path, metadata={"project": "NeuroForge", "day": 13})

    restored = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))
    restored, metadata = load_model(restored, path, return_metadata=True)
    restored_prediction = predict(restored, sample)
    torch.testing.assert_close(original, restored_prediction)

    batches = predict_batches(restored, [sample[:1], sample[1:]])
    print("\\n========== NEUROFORGE DAY 13 ==========")
    print(f"Saved model: {path}")
    print(f"Metadata: {metadata}")
    print(f"Predictions before save: {original.flatten().tolist()}")
    print(f"Predictions after load:  {restored_prediction.flatten().tolist()}")
    print(f"Batch outputs: {len(batches)}")
    print("Save/load prediction verification: PASSED")
    print("=======================================")


if __name__ == "__main__":
    main()
