import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from linear_to_neural.metrics import roc_auc_score_from_scratch


AUC_TOLERANCE = 1e-12


def test_roc_auc_is_one_for_perfect_ranking():
    targets = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])

    assert roc_auc_score_from_scratch(targets, scores) == pytest.approx(
        1.0, abs=AUC_TOLERANCE
    )


def test_roc_auc_is_zero_for_reversed_ranking():
    targets = np.array([0, 0, 1, 1])
    scores = np.array([0.9, 0.8, 0.2, 0.1])

    assert roc_auc_score_from_scratch(targets, scores) == pytest.approx(
        0.0, abs=AUC_TOLERANCE
    )


def test_roc_auc_is_half_when_all_scores_are_tied():
    targets = np.array([0, 1, 0, 1, 1, 0])
    scores = np.ones_like(targets, dtype=float)

    assert roc_auc_score_from_scratch(targets, scores) == pytest.approx(
        0.5, abs=AUC_TOLERANCE
    )


def test_roc_auc_with_multiple_ties_matches_sklearn():
    targets = np.array([0, 1, 0, 1, 0, 1, 1, 0])
    scores = np.array([0.1, 0.8, 0.4, 0.8, 0.4, 0.4, 0.6, 0.1])

    custom_auc = roc_auc_score_from_scratch(targets, scores)
    reference_auc = roc_auc_score(targets, scores)

    assert custom_auc == pytest.approx(reference_auc, abs=AUC_TOLERANCE)


def test_roc_auc_regression_for_repeated_fpr_steps():
    targets = np.array([0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0])
    scores = np.array(
        [
            0.71203075,
            0.95169272,
            0.50541208,
            0.79951289,
            0.87453641,
            0.28000201,
            0.48157049,
            0.64266753,
            0.70440637,
            0.42927227,
            0.19713221,
            0.90750848,
            0.76979457,
            0.21949112,
            0.32645428,
        ]
    )

    custom_auc = roc_auc_score_from_scratch(targets, scores)
    reference_auc = roc_auc_score(targets, scores)

    assert custom_auc == pytest.approx(reference_auc, abs=AUC_TOLERANCE)


@pytest.mark.parametrize(
    "targets",
    [np.zeros(4, dtype=int), np.ones(4, dtype=int)],
)
def test_roc_auc_requires_both_classes(targets):
    with pytest.raises(ValueError, match="both classes"):
        roc_auc_score_from_scratch(targets, np.arange(4, dtype=float))


@pytest.mark.parametrize(
    ("targets", "scores"),
    [
        (np.array([[0, 1]]), np.array([0.1, 0.9])),
        (np.array([0, 1]), np.array([[0.1, 0.9]])),
    ],
)
def test_roc_auc_requires_one_dimensional_inputs(targets, scores):
    with pytest.raises(ValueError, match="one-dimensional"):
        roc_auc_score_from_scratch(targets, scores)
