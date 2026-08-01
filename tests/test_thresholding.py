import numpy as np
import pytest
from sklearn.metrics import brier_score_loss, fbeta_score

from linear_to_neural.metrics import brier_score, fbeta_score_from_scratch, specificity_score
from linear_to_neural.thresholding import (
    _threshold_candidates,
    _threshold_tie_break_key,
    select_probability_threshold,
)


def test_brier_f2_and_specificity_match_reference_conventions():
    targets = np.array([0, 0, 1, 1, 1])
    probabilities = np.array([0.05, 0.7, 0.4, 0.8, 0.95])
    predictions = (probabilities >= 0.5).astype(int)

    assert brier_score(targets, probabilities) == pytest.approx(
        brier_score_loss(targets, probabilities), abs=1e-15
    )
    assert brier_score(np.zeros(2, dtype=int), np.array([0.1, 0.2])) == pytest.approx(
        brier_score_loss(np.zeros(2, dtype=int), np.array([0.1, 0.2])), abs=1e-15
    )
    assert fbeta_score_from_scratch(targets, predictions, beta=2.0) == pytest.approx(
        fbeta_score(targets, predictions, beta=2.0, zero_division=0), abs=1e-15
    )
    assert specificity_score(targets, predictions) == pytest.approx(0.5)
    assert fbeta_score_from_scratch(np.array([0, 1]), np.array([0, 0]), beta=2.0) == 0.0


@pytest.mark.parametrize("objective", ["f1", "f2"])
def test_threshold_selection_matches_exhaustive_candidate_evaluation(objective):
    targets = np.array([0, 1, 0, 1, 1, 0])
    probabilities = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
    before_targets = targets.copy()
    before_probabilities = probabilities.copy()

    result = select_probability_threshold(targets, probabilities, objective=objective)

    assert result.metric_name == objective
    assert result.number_of_candidates == len(np.unique(probabilities)) + 1
    predictions = (probabilities >= result.threshold).astype(int)
    expected = (
        fbeta_score_from_scratch(targets, predictions, beta=1.0)
        if objective == "f1"
        else fbeta_score_from_scratch(targets, predictions, beta=2.0)
    )
    assert result.metric_value == pytest.approx(expected)
    np.testing.assert_array_equal(targets, before_targets)
    np.testing.assert_array_equal(probabilities, before_probabilities)


def test_candidates_cover_all_positive_all_negative_and_probability_ties():
    targets = np.array([0, 1, 0, 1])
    probabilities = np.array([0.5, 0.5, 0.5, 0.5])
    result = select_probability_threshold(targets, probabilities, objective="f1")
    assert result.number_of_candidates == 2
    assert result.recall == 1.0
    assert result.threshold < 0.5

    candidates = _threshold_candidates(probabilities)
    assert np.all(probabilities >= candidates[0])
    assert np.all(probabilities < candidates[-1])
    assert candidates.tolist() == [
        np.nextafter(0.5, -np.inf),
        np.nextafter(0.5, np.inf),
    ]


def test_tie_breaking_prefers_recall_then_distance_to_half_then_lower_threshold():
    # The first case exercises the selector with equal best F1 and unequal recall.
    recall_result = select_probability_threshold(
        np.array([1, 0, 0, 1]),
        np.linspace(0.1, 0.9, 4),
        objective="f1",
    )
    assert recall_result.recall == 1.0
    assert recall_result.threshold == np.nextafter(0.1, -np.inf)

    # The remaining criteria are checked exactly at the comparator level because
    # distinct threshold states with equal F-score and recall have the same
    # confusion matrix in ordinary binary thresholding.
    assert _threshold_tie_break_key(0.8, 0.7, 0.55) < _threshold_tie_break_key(
        0.8, 0.7, 0.2
    )
    assert _threshold_tie_break_key(0.8, 0.7, 0.4) < _threshold_tie_break_key(
        0.8, 0.7, 0.6
    )


@pytest.mark.parametrize(
    "targets,probabilities,objective",
    [
        (np.array([0, 1]), np.array([0.2, np.nan]), "f1"),
        (np.array([0, 1]), np.array([0.2, np.inf]), "f1"),
        (np.array([0, 1]), np.array([-0.1, 0.8]), "f1"),
        (np.array([0, 1]), np.array([0.2, 1.1]), "f1"),
        (np.array([-1, 1]), np.array([0.2, 0.8]), "f1"),
        (np.array([0, 0]), np.array([0.2, 0.8]), "f1"),
        (np.array([0, 1]), np.array([0.2]), "f1"),
        (np.array([[0, 1]]), np.array([0.2, 0.8]), "f1"),
        (np.array([0, 1]), np.array([[0.2, 0.8]]), "f1"),
        (np.array([0, 1]), np.array([0.2, 0.8]), "accuracy"),
    ],
)
def test_threshold_selection_rejects_invalid_inputs(targets, probabilities, objective):
    with pytest.raises(ValueError):
        select_probability_threshold(targets, probabilities, objective=objective)


def test_threshold_selection_preserves_global_rng():
    np.random.seed(802)
    expected = np.random.random(6)
    np.random.seed(802)
    select_probability_threshold(
        np.array([0, 1, 0, 1]), np.array([0.1, 0.2, 0.7, 0.8]), objective="f2"
    )
    np.testing.assert_array_equal(np.random.random(6), expected)
