import numpy as np


def accuracy_score(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.ndim != 1 or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty one-dimensional arrays")
    return float(np.mean(y_true == y_pred))


def confusion_matrix_values(y_true, y_pred):
    true_positives = np.sum((y_true == 1) & (y_pred == 1))
    true_negatives = np.sum((y_true == 0) & (y_pred == 0))
    false_positives = np.sum((y_true == 0) & (y_pred == 1))
    false_negatives = np.sum((y_true == 1) & (y_pred == 0))

    return true_positives, true_negatives, false_positives, false_negatives


def precision_score(y_true, y_pred):
    true_positives, _, false_positives, _ = confusion_matrix_values(y_true, y_pred)
    denominator = true_positives + false_positives
    return 0.0 if denominator == 0 else true_positives / denominator


def recall_score(y_true, y_pred):
    true_positives, _, _, false_negatives = confusion_matrix_values(y_true, y_pred)
    denominator = true_positives + false_negatives
    return 0.0 if denominator == 0 else true_positives / denominator


def f1_score(y_true, y_pred):
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    denominator = precision + recall
    return 0.0 if denominator == 0 else 2 * precision * recall / denominator


def compute_roc_curve(y_true, y_scores):
    thresholds = np.sort(np.unique(y_scores))[::-1]
    thresholds = np.concatenate(([1.1], thresholds, [-0.1]))

    tpr_values = []
    fpr_values = []

    for threshold in thresholds:
        y_pred = (y_scores >= threshold).astype(int)
        tp, tn, fp, fn = confusion_matrix_values(y_true, y_pred)

        tpr = 0.0 if tp + fn == 0 else tp / (tp + fn)
        fpr = 0.0 if fp + tn == 0 else fp / (fp + tn)

        tpr_values.append(tpr)
        fpr_values.append(fpr)

    return np.array(fpr_values), np.array(tpr_values), thresholds


def roc_auc_score_manual(y_true, y_scores):
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)

    if y_true.ndim != 1 or y_scores.ndim != 1:
        raise ValueError("y_true and y_scores must be one-dimensional")
    if y_true.size != y_scores.size:
        raise ValueError("y_true and y_scores must have the same length")
    if y_true.size == 0:
        raise ValueError("y_true and y_scores must not be empty")
    if not np.all(np.isin(y_true, [0, 1])):
        raise ValueError("y_true must contain only labels 0 and 1")
    if np.unique(y_true).size != 2:
        raise ValueError("y_true must contain both classes 0 and 1")
    if not np.all(np.isfinite(y_scores)):
        raise ValueError("y_scores must contain only finite values")

    order = np.argsort(y_scores, kind="mergesort")
    sorted_scores = y_scores[order]
    ranks = np.empty(y_scores.size, dtype=float)

    start = 0
    while start < sorted_scores.size:
        end = start + 1
        while end < sorted_scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1

        average_rank = (start + end + 1) / 2.0
        ranks[order[start:end]] = average_rank
        start = end

    positive_mask = y_true == 1
    n_positive = np.count_nonzero(positive_mask)
    n_negative = y_true.size - n_positive
    positive_rank_sum = np.sum(ranks[positive_mask])

    mann_whitney_u = positive_rank_sum - n_positive * (n_positive + 1) / 2.0
    return mann_whitney_u / (n_positive * n_negative)
