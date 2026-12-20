"""Day 10: NeuroForge integrated dataset pipeline demo."""

import csv
from pathlib import Path

from data.pipeline import DatasetPipeline


def main():
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "outputs"
    output_dir.mkdir(exist_ok=True)
    csv_path = output_dir / "day10_pipeline_sample.csv"

    if not csv_path.exists():
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["hours", "practice", "marks"])
            writer.writerows([
                [1, 2, 30], [2, 3, 40], [3, "", 50], [4, 5, 60],
                [5, 6, 70], [6, 7, 80], [7, 8, 90], [8, 9, 95],
                [9, 10, 98], [10, 11, 99],
            ])

    pipeline = DatasetPipeline(
        file_path=csv_path,
        target_column="marks",
        test_size=0.2,
        random_state=42,
        imputation_strategy="mean",
        scaling_method="standard",
        batch_size=4,
    )
    result = pipeline.prepare()

    print("\n========== NEUROFORGE DAY 10 ==========")
    print("Dataset pipeline completed successfully.")
    for key, value in result["summary"].items():
        print(f"{key}: {value}")
    print("Feature names:", result["feature_names"])

    features, targets = next(iter(result["train_loader"]))
    print("Training batch feature shape:", tuple(features.shape))
    print("Training batch target shape:", tuple(targets.shape))
    print("=======================================\n")


if __name__ == "__main__":
    main()
