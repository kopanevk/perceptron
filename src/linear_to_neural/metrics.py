from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class BinaryClassificationMetrics:
    """Store binary classification metrics values."""
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    pr_auc: float | None
    log_loss: float | None
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]

    def to_dict(self):
        return asdict(self)


def _validate_one_dimensional_numeric(values, name):
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{name} must contain numeric values")
    float_array = np.array(array, dtype=float, copy=True)
    if not np.all(np.isfinite(float_array)):
        raise ValueError(f"{name} must contain only finite values")
    return float_array


def _validate_binary_labels(values, name, require_both=False):
    array = _validate_one_dimensional_numeric(values, name)
    if not np.all(np.isin(array, [0.0, 1.0])):
        raise ValueError(f"{name} must contain only labels 0 and 1")
    if require_both and np.unique(array).size != 2:
        raise ValueError(f"{name} must contain both classes 0 and 1")
    return array.astype(int)


def _validate_label_pair(y_true, y_pred):
    true_array = _validate_binary_labels(y_true, "y_true")
    prediction_array = _validate_binary_labels(y_pred, "y_pred")
    if true_array.size != prediction_array.size:
        raise ValueError("y_true and y_pred must have the same length")
    return true_array, prediction_array


def _validate_scores(y_true, scores, score_name="scores"):
    true_array = _validate_binary_labels(y_true, "y_true", require_both=True)
    score_array = _validate_one_dimensional_numeric(scores, score_name)
    if true_array.size != score_array.size:
        raise ValueError(f"y_true and {score_name} must have the same length")
    return true_array, score_array


def confusion_matrix(y_true, y_pred):
    """Return a 2x2 matrix in the fixed label order ``[0, 1]``."""
    true_array, prediction_array = _validate_label_pair(y_true, y_pred)
    true_negatives = np.sum((true_array == 0) & (prediction_array == 0))
    false_positives = np.sum((true_array == 0) & (prediction_array == 1))
    false_negatives = np.sum((true_array == 1) & (prediction_array == 0))
    true_positives = np.sum((true_array == 1) & (prediction_array == 1))
    return np.array(
        [[true_negatives, false_positives], [false_negatives, true_positives]],
        dtype=int,
    )


def confusion_matrix_values(y_true, y_pred):
    """Compute matrix values."""
    matrix = confusion_matrix(y_true, y_pred)
    true_negatives, false_positives = matrix[0]
    false_negatives, true_positives = matrix[1]
    return true_positives, true_negatives, false_positives, false_negatives


def accuracy_score(y_true, y_pred):
    """Compute score."""
    true_array, prediction_array = _validate_label_pair(y_true, y_pred)
    return float(np.mean(true_array == prediction_array))


def balanced_accuracy_score(y_true, y_pred):
    """Mean class recall; a missing class contributes zero recall."""
    true_positives, true_negatives, false_positives, false_negatives = (
        confusion_matrix_values(y_true, y_pred)
    )
    positive_total = true_positives + false_negatives
    negative_total = true_negatives + false_positives
    sensitivity = 0.0 if positive_total == 0 else true_positives / positive_total
    specificity = 0.0 if negative_total == 0 else true_negatives / negative_total
    return float((sensitivity + specificity) / 2.0)


def precision_score(y_true, y_pred):
    """Compute score."""
    true_positives, _, false_positives, _ = confusion_matrix_values(y_true, y_pred)
    denominator = true_positives + false_positives
    return 0.0 if denominator == 0 else float(true_positives / denominator)


def recall_score(y_true, y_pred):
    """Compute score."""
    true_positives, _, _, false_negatives = confusion_matrix_values(y_true, y_pred)
    denominator = true_positives + false_negatives
    return 0.0 if denominator == 0 else float(true_positives / denominator)


def f1_score(y_true, y_pred):
    """Compute score."""
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    denominator = precision + recall
    return 0.0 if denominator == 0 else float(2.0 * precision * recall / denominator)


def fbeta_score_from_scratch(y_true, y_pred, *, beta):
    """Compute score from scratch."""
    if isinstance(beta, (bool, np.bool_)) or not isinstance(
        beta, (int, float, np.integer, np.floating)
    ):
        raise TypeError("beta must be a real number")
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    beta_squared = float(beta) ** 2
    denominator = beta_squared * precision + recall
    if denominator == 0.0:
        return 0.0
    return float((1.0 + beta_squared) * precision * recall / denominator)


def specificity_score(y_true, y_pred):
    """Compute score."""
    _, true_negatives, false_positives, _ = confusion_matrix_values(y_true, y_pred)
    denominator = true_negatives + false_positives
    return 0.0 if denominator == 0 else float(true_negatives / denominator)


def compute_roc_curve(y_true, y_scores):
    """Compute roc curve."""
    true_array, score_array = _validate_scores(y_true, y_scores, "y_scores")
    thresholds = np.sort(np.unique(score_array))[::-1]
    thresholds = np.concatenate(([np.inf], thresholds, [-np.inf]))
    tpr_values = []
    fpr_values = []
    for threshold in thresholds:
        predictions = (score_array >= threshold).astype(int)
        tp, tn, fp, fn = confusion_matrix_values(true_array, predictions)
        tpr_values.append(tp / (tp + fn))
        fpr_values.append(fp / (fp + tn))
    return np.array(fpr_values), np.array(tpr_values), thresholds


def roc_auc_score_from_scratch(y_true, y_scores):
    """Rank-based ROC-AUC with average ranks for tied scores."""
    true_array, score_array = _validate_scores(y_true, y_scores, "y_scores")
    order = np.argsort(score_array, kind="mergesort")
    sorted_scores = score_array[order]
    ranks = np.empty(score_array.size, dtype=float)
    start = 0
    while start < sorted_scores.size:
        end = start + 1
        while end < sorted_scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + end + 1) / 2.0
        start = end

    positive_mask = true_array == 1
    n_positive = np.count_nonzero(positive_mask)
    n_negative = true_array.size - n_positive
    positive_rank_sum = np.sum(ranks[positive_mask])
    mann_whitney_u = positive_rank_sum - n_positive * (n_positive + 1) / 2.0
    return float(mann_whitney_u / (n_positive * n_negative))


def average_precision_score_from_scratch(y_true, y_scores):
    """Average precision using threshold groups, matching sklearn's convention."""
    true_array, score_array = _validate_scores(y_true, y_scores, "y_scores")
    order = np.argsort(-score_array, kind="mergesort")
    sorted_scores = score_array[order]
    sorted_targets = true_array[order]
    n_positive = np.count_nonzero(sorted_targets == 1)
    true_positives = 0
    false_positives = 0
    previous_recall = 0.0
    average_precision = 0.0
    start = 0

    while start < sorted_scores.size:
        end = start + 1
        while end < sorted_scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        group = sorted_targets[start:end]
        true_positives += int(np.count_nonzero(group == 1))
        false_positives += int(np.count_nonzero(group == 0))
        recall = true_positives / n_positive
        precision = true_positives / (true_positives + false_positives)
        average_precision += (recall - previous_recall) * precision
        previous_recall = recall
        start = end

    return float(average_precision)


def binary_log_loss(y_true, probability_class_1):
    """Compute log loss."""
    true_array, probabilities = _validate_scores(
        y_true, probability_class_1, "probability_class_1"
    )
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("probability_class_1 must contain values in [0, 1]")
    epsilon = np.finfo(float).eps
    clipped = np.clip(probabilities, epsilon, 1.0 - epsilon)
    return float(
        -np.mean(
            true_array * np.log(clipped)
            + (1 - true_array) * np.log1p(-clipped)
        )
    )


def brier_score(y_true, probability_class_1):
    """Compute brier score."""
    true_array = _validate_binary_labels(y_true, "y_true")
    probabilities = _validate_one_dimensional_numeric(
        probability_class_1, "probability_class_1"
    )
    if true_array.size != probabilities.size:
        raise ValueError("y_true and probability_class_1 must have the same length")
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("probability_class_1 must contain values in [0, 1]")
    return float(np.mean((probabilities - true_array) ** 2))


def evaluate_binary_classification(
    y_true,
    y_pred,
    *,
    scores=None,
    probabilities=None,
):
    """Evaluate binary classification."""
    true_array, prediction_array = _validate_label_pair(y_true, y_pred)
    matrix = confusion_matrix(true_array, prediction_array)
    ranking_scores = scores if scores is not None else probabilities
    roc_auc = None
    pr_auc = None
    if ranking_scores is not None:
        roc_auc = roc_auc_score_from_scratch(true_array, ranking_scores)
        pr_auc = average_precision_score_from_scratch(true_array, ranking_scores)
    log_loss = (
        None if probabilities is None else binary_log_loss(true_array, probabilities)
    )
    return BinaryClassificationMetrics(
        accuracy=accuracy_score(true_array, prediction_array),
        balanced_accuracy=balanced_accuracy_score(true_array, prediction_array),
        precision=precision_score(true_array, prediction_array),
        recall=recall_score(true_array, prediction_array),
        f1=f1_score(true_array, prediction_array),
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        log_loss=log_loss,
        confusion_matrix=(
            (int(matrix[0, 0]), int(matrix[0, 1])),
            (int(matrix[1, 0]), int(matrix[1, 1])),
        ),
    )
