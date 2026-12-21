"""NeuroForge Day 14 complete integration demonstration."""

from pathlib import Path

import numpy as np
import pandas as pd

from data.pipeline import DatasetPipeline
from training.workflow import RegressionWorkflow


def main():
    data_dir = Path("data")
    output_dir = Path("outputs")

    data_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)

    csv_path = data_dir / "day14_sample.csv"

    rng = np.random.default_rng(14)
    x1 = rng.uniform(0, 10, 120)
    x2 = rng.uniform(0, 5, 120)
    target = 3 * x1 + 2 * x2 + 1 + rng.normal(0, 0.2, 120)

    pd.DataFrame({
        "feature_one": x1,
        "feature_two": x2,
        "target": target,
    }).to_csv(csv_path, index=False)

    pipeline = DatasetPipeline(
        file_path=csv_path,
        target_column="target",
        test_size=0.2,
        random_state=42,
        batch_size=16,
    )

    workflow = RegressionWorkflow(pipeline)

    result = workflow.run(
        epochs=50,
        model_path=output_dir / "day14_integrated_model.pt",
        checkpoint_path=output_dir / "day14_best_checkpoint.pt",
    )

    print("\n========== NEUROFORGE DAY 14 ==========")
    print("\nDataset summary:")
    for key, value in result["summary"].items():
        print(f"{key}: {value}")

    print("\nTraining:")
    print("Epochs completed:", len(result["history"]["train_loss"]))
    print("Best epoch:", result["history"]["best_epoch"])
    print("Best loss:", result["history"]["best_loss"])

    print("\nEvaluation:")
    for key in ("mse", "mae", "rmse", "r2"):
        print(f"{key.upper()}: {result['metrics'][key]:.6f}")

    sample = result["summary"]
    first_features = workflow.prepared_data["X_test"][:3]
    predictions = workflow.predict(first_features)

    print("\nPredictions on 3 preprocessed test samples:")
    print(predictions.flatten().tolist())

    print("\nSaved model:", result["model_path"])
    print("Saved checkpoint:", result["checkpoint_path"])
    print("\nDAY 14 INTEGRATION DEMO: PASSED")


if __name__ == "__main__":
    main()
