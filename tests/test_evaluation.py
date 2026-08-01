import numpy as np
import pytest
from sklearn.metrics import (
    accuracy_score as sklearn_accuracy,
    average_precision_score,
    balanced_accuracy_score as sklearn_balanced_accuracy,
    confusion_matrix as sklearn_confusion_matrix,
    f1_score as sklearn_f1,
    log_loss as sklearn_log_loss,
    precision_score as sklearn_precision,
    recall_score as sklearn_recall,
)

from linear_to_neural.metrics import (
    BinaryClassificationMetrics,
    accuracy_score,
    average_precision_score_from_scratch,
    balanced_accuracy_score,
    binary_log_loss,
    confusion_matrix,
    evaluate_binary_classification,
    f1_score,
    precision_score,
    recall_score,
)


def _classification_outputs():
    targets = np.array([0, 0, 0, 1, 1, 1])
    predictions = np.array([0, 1, 0, 1, 0, 1])
    scores = np.array([0.1, 0.7, 0.2, 0.9, 0.4, 0.8])
    return targets, predictions, scores


def test_binary_classification_metrics_contains_expected_values():
    targets, predictions, scores = _classification_outputs()

    metrics = evaluate_binary_classification(
        targets,
        predictions,
        scores=scores,
        probabilities=scores,
    )

    assert isinstance(metrics, BinaryClassificationMetrics)
    assert metrics.accuracy == pytest.approx(4 / 6)
    assert metrics.balanced_accuracy == pytest.approx(4 / 6)
    assert metrics.confusion_matrix == ((2, 1), (1, 2))
    assert metrics.roc_auc is not None
    assert metrics.pr_auc is not None
    assert metrics.log_loss is not None


def test_accuracy_matches_sklearn():
    targets, predictions, _ = _classification_outputs()
    assert accuracy_score(targets, predictions) == pytest.approx(
        sklearn_accuracy(targets, predictions)
    )


def test_balanced_accuracy_matches_sklearn():
    targets, predictions, _ = _classification_outputs()
    assert balanced_accuracy_score(targets, predictions) == pytest.approx(
        sklearn_balanced_accuracy(targets, predictions)
    )


def test_precision_recall_and_f1_match_sklearn():
    targets, predictions, _ = _classification_outputs()
    assert precision_score(targets, predictions) == pytest.approx(
        sklearn_precision(targets, predictions, zero_division=0)
    )
    assert recall_score(targets, predictions) == pytest.approx(
        sklearn_recall(targets, predictions, zero_division=0)
    )
    assert f1_score(targets, predictions) == pytest.approx(
        sklearn_f1(targets, predictions, zero_division=0)
    )


def test_confusion_matrix_uses_fixed_zero_one_label_order():
    targets, predictions, _ = _classification_outputs()
    expected = sklearn_confusion_matrix(targets, predictions, labels=[0, 1])

    np.testing.assert_array_equal(confusion_matrix(targets, predictions), expected)


def test_average_precision_matches_sklearn_with_tied_scores():
    targets = np.array([0, 1, 0, 1, 0, 1, 1, 0])
    scores = np.array([0.1, 0.8, 0.4, 0.8, 0.4, 0.4, 0.6, 0.1])

    assert average_precision_score_from_scratch(targets, scores) == pytest.approx(
        average_precision_score(targets, scores), abs=1e-12
    )


def test_binary_log_loss_matches_sklearn():
    targets = np.array([0, 1, 0, 1])
    probabilities = np.array([0.1, 0.8, 0.3, 0.9])
    reference_probabilities = np.column_stack(
        (1.0 - probabilities, probabilities)
    )

    assert binary_log_loss(targets, probabilities) == pytest.approx(
        sklearn_log_loss(targets, reference_probabilities, labels=[0, 1]),
        abs=1e-12,
    )


def test_probability_metric_is_none_when_probabilities_are_unavailable():
    targets, predictions, scores = _classification_outputs()

    metrics = evaluate_binary_classification(
        targets, predictions, scores=scores, probabilities=None
    )

    assert metrics.roc_auc is not None
    assert metrics.pr_auc is not None
    assert metrics.log_loss is None


def test_metric_functions_do_not_modify_inputs():
    targets, predictions, scores = _classification_outputs()
    originals = (targets.copy(), predictions.copy(), scores.copy())

    evaluate_binary_classification(
        targets, predictions, scores=scores, probabilities=scores
    )

    for actual, expected in zip((targets, predictions, scores), originals):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("targets", "predictions", "scores"),
    [
        (np.array([[0, 1]]), np.array([0, 1]), np.array([0.1, 0.9])),
        (np.array([0, 1]), np.array([[0, 1]]), np.array([0.1, 0.9])),
        (np.array([0, 2]), np.array([0, 1]), np.array([0.1, 0.9])),
        (np.array([0, 1]), np.array([0, 1, 0]), np.array([0.1, 0.9])),
        (np.array([0, 1]), np.array([0, 1]), np.array([0.1, np.inf])),
    ],
)
def test_invalid_metric_inputs_are_rejected(targets, predictions, scores):
    with pytest.raises(ValueError):
        evaluate_binary_classification(targets, predictions, scores=scores)
