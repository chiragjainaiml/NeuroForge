"""NeuroForge Day 12 classification evaluation demonstration."""

from training.classification_metrics import ClassificationEvaluator


def main():
    labels = ["cat", "dog", "bird"]
    y_true = ["cat", "dog", "bird", "cat", "dog", "bird", "cat", "dog", "bird"]
    scores = [
        [0.90, 0.05, 0.05], [0.10, 0.80, 0.10], [0.05, 0.10, 0.85],
        [0.70, 0.20, 0.10], [0.15, 0.75, 0.10], [0.10, 0.15, 0.75],
        [0.45, 0.40, 0.15], [0.20, 0.65, 0.15], [0.10, 0.20, 0.70],
    ]
    result = ClassificationEvaluator.evaluate(y_true, scores, labels=labels)
    print("========== NEUROFORGE DAY 12 ==========")
    print("Classification evaluation completed successfully.")
    print(f"Accuracy: {result['accuracy']:.4f}")
    print(f"Macro Precision: {result['macro_avg']['precision']:.4f}")
    print(f"Macro Recall: {result['macro_avg']['recall']:.4f}")
    print(f"Macro F1: {result['macro_avg']['f1']:.4f}")
    print(f"Weighted F1: {result['weighted_avg']['f1']:.4f}")
    print("\n" + ClassificationEvaluator.format_report(result))
    print("=======================================")


if __name__ == "__main__":
    main()
