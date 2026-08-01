"""Deterministic threshold selection from validation probabilities only."""

from dataclasses import dataclass

import numpy as np

from .metrics import (
    balanced_accuracy_score,
    f1_score,
    fbeta_score_from_scratch,
    precision_score,
    recall_score,
)


@dataclass(frozen=True)
class ThresholdSelectionResult:
    """Store threshold selection result values."""
    threshold: float
    metric_name: str
    metric_value: float
    precision: float
    recall: float
    f1: float
    f2: float
    balanced_accuracy: float
    number_of_candidates: int


def _validate_inputs(targets, probabilities, objective):
    target_array = np.asarray(targets)
    probability_array = np.asarray(probabilities)
    if target_array.ndim != 1:
        raise ValueError("targets must be one-dimensional")
    if probability_array.ndim != 1:
        raise ValueError("probabilities must be one-dimensional")
    if target_array.size == 0 or target_array.size != probability_array.size:
        raise ValueError("targets and probabilities must have the same non-zero length")
    if np.issubdtype(target_array.dtype, np.bool_) or not np.issubdtype(
        target_array.dtype, np.integer
    ):
        raise ValueError("targets must contain integer labels 0 and 1")
    if not np.all(np.isin(target_array, [0, 1])):
        raise ValueError("targets must contain only labels 0 and 1")
    if np.unique(target_array).size != 2:
        raise ValueError("targets must contain both classes 0 and 1")
    if not np.issubdtype(probability_array.dtype, np.number):
        raise ValueError("probabilities must be numeric")
    probabilities_float = np.array(probability_array, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(probabilities_float)):
        raise ValueError("probabilities must contain only finite values")
    if np.any((probabilities_float < 0.0) | (probabilities_float > 1.0)):
        raise ValueError("probabilities must be in [0, 1]")
    if objective not in ("f1", "f2"):
        raise ValueError("objective must be 'f1' or 'f2'")
    return np.array(target_array, dtype=int, copy=True), probabilities_float


def _threshold_candidates(probabilities):
    unique = np.unique(probabilities)
    lower = np.nextafter(unique[0], -np.inf)
    upper = np.nextafter(unique[-1], np.inf)
    if unique.size == 1:
        return np.array([lower, upper], dtype=np.float64)
    midpoints = unique[:-1] + (unique[1:] - unique[:-1]) / 2.0
    return np.concatenate(([lower], midpoints, [upper])).astype(np.float64)


def _threshold_tie_break_key(metric_value, recall, threshold):
    """Order candidates by objective, recall, proximity to 0.5, then value."""
    return (-metric_value, -recall, abs(float(threshold) - 0.5), float(threshold))


def select_probability_threshold(targets, probabilities, *, objective):
    """Select probability threshold."""
    target_array, probability_array = _validate_inputs(
        targets, probabilities, objective
    )
    candidates = _threshold_candidates(probability_array)
    evaluated = []
    for threshold in candidates:
        predictions = (probability_array >= threshold).astype(int)
        precision = precision_score(target_array, predictions)
        recall = recall_score(target_array, predictions)
        f1 = f1_score(target_array, predictions)
        f2 = fbeta_score_from_scratch(target_array, predictions, beta=2.0)
        metric_value = f1 if objective == "f1" else f2
        evaluated.append(
            (
                *_threshold_tie_break_key(metric_value, recall, threshold),
                precision,
                recall,
                f1,
                f2,
                balanced_accuracy_score(target_array, predictions),
            )
        )
    best = min(evaluated, key=lambda row: row[:4])
    return ThresholdSelectionResult(
        threshold=best[3],
        metric_name=objective,
        metric_value=-best[0],
        precision=best[4],
        recall=best[5],
        f1=best[6],
        f2=best[7],
        balanced_accuracy=best[8],
        number_of_candidates=len(candidates),
    )
