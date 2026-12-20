import numpy as np
import pytest

from training.classification_metrics import ClassificationEvaluator


def test_perfect_binary_classification_metrics():
    result = ClassificationEvaluator.evaluate([0, 1, 0, 1], [0, 1, 0, 1])
    assert result["accuracy"] == 1.0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0
    np.testing.assert_array_equal(result["confusion_matrix"], [[2, 0], [0, 2]])


def test_confusion_matrix_uses_true_rows_and_predicted_columns():
    result = ClassificationEvaluator.evaluate(["cat", "cat", "dog"], ["cat", "dog", "dog"], labels=["cat", "dog"])
    np.testing.assert_array_equal(result["confusion_matrix"], [[1, 1], [0, 1]])


def test_multiclass_macro_and_weighted_metrics():
    result = ClassificationEvaluator.evaluate([0, 0, 1, 1, 2], [0, 1, 1, 1, 0], labels=[0, 1, 2])
    assert 0 <= result["macro_avg"]["f1"] <= 1
    assert 0 <= result["weighted_avg"]["f1"] <= 1
    assert result["classification_report"]["2"]["support"] == 1


def test_probability_scores_are_converted_to_labels():
    scores = [[0.8, 0.2], [0.1, 0.9], [0.7, 0.3]]
    result = ClassificationEvaluator.evaluate(["a", "b", "a"], scores, labels=["a", "b"])
    assert result["accuracy"] == 1.0
    assert result["predictions"].tolist() == ["a", "b", "a"]


def test_labels_can_include_absent_class():
    result = ClassificationEvaluator.evaluate([0, 0], [0, 0], labels=[0, 1])
    assert result["confusion_matrix"].shape == (2, 2)
    assert result["classification_report"]["1"]["support"] == 0


def test_empty_targets_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        ClassificationEvaluator.evaluate([], [])


def test_mismatched_lengths_rejected():
    with pytest.raises(ValueError, match="same number"):
        ClassificationEvaluator.evaluate([0, 1], [0])


def test_invalid_prediction_dimensions_rejected():
    with pytest.raises(ValueError, match="1D label array or 2D score"):
        ClassificationEvaluator.evaluate([0, 1], np.zeros((2, 2, 1)))


def test_duplicate_labels_rejected():
    with pytest.raises(ValueError, match="duplicates"):
        ClassificationEvaluator.evaluate([0, 1], [0, 1], labels=[0, 0])


def test_unknown_label_rejected():
    with pytest.raises(ValueError, match="declared labels"):
        ClassificationEvaluator.evaluate([0, 1], [0, 2], labels=[0, 1])


def test_score_shape_must_match_labels():
    with pytest.raises(ValueError, match="Score columns"):
        ClassificationEvaluator.evaluate([0, 1], [[0.2, 0.8, 0.0], [0.8, 0.2, 0.0]], labels=[0, 1])


def test_report_format_is_readable():
    result = ClassificationEvaluator.evaluate(["no", "yes"], ["no", "yes"])
    text = ClassificationEvaluator.format_report(result)
    assert "Classification Report" in text
    assert "confusion_matrix" in text
    assert "accuracy: 1.0000" in text


def test_zero_division_policy_validation():
    with pytest.raises(ValueError, match="zero_division"):
        ClassificationEvaluator.evaluate([0, 1], [0, 0], zero_division=2)
