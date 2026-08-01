"""Nested repeated-CV evaluation on sklearn's bundled breast-cancer dataset."""

from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

import numpy as np
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

try:
    import torch
except ImportError as error:
    raise ImportError(
        "Install the PyTorch extra with `pip install -e '.[torch]'`."
    ) from error

from .datasets import RealBinaryDataset, load_breast_cancer_dataset
from .evaluation import _git_commit_hash, _write_csv, bootstrap_confidence_interval
from .metrics import (
    accuracy_score,
    average_precision_score_from_scratch,
    balanced_accuracy_score,
    binary_log_loss,
    brier_score,
    compute_roc_curve,
    confusion_matrix,
    f1_score,
    fbeta_score_from_scratch,
    precision_score,
    recall_score,
    roc_auc_score_from_scratch,
    specificity_score,
)
from .models import LogisticRegressionFromScratch, MLPBinaryClassifierFromScratch
from .preprocessing import StandardScalerFromScratch
from .thresholding import select_probability_threshold
from .torch_models import TorchMLPBinaryClassifier
from .torch_models.parity import numpy_parameter_state


MODEL_NAMES = (
    "prior_dummy",
    "custom_logistic",
    "sklearn_logistic",
    "numpy_mlp",
    "torch_mlp",
)
THRESHOLD_POLICIES = (
    "default_0_5",
    "inner_oof_best_f1",
    "inner_oof_best_f2",
)
PROBABILITY_METRICS = ("roc_auc", "pr_auc", "log_loss", "brier_score")
THRESHOLD_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "f2",
    "predicted_positive_share",
)
DEFAULT_OUTER_SEED = 20_240_801

REQUIRED_TABLE_FILENAMES = (
    "dataset_summary.csv",
    "feature_summary.csv",
    "outer_predictions.csv",
    "per_fold_probability_metrics.csv",
    "per_fold_threshold_metrics.csv",
    "probability_metric_summary.csv",
    "threshold_metric_summary.csv",
    "selected_thresholds.csv",
    "paired_comparisons.csv",
    "logistic_coefficients.csv",
    "logistic_coefficient_stability.csv",
    "experiment_metadata.json",
)

OUTER_PREDICTION_COLUMNS = (
    "outer_repeat", "outer_fold", "original_sample_index", "model", "target",
    "probability_malignant", "prediction_default_0_5", "selected_f1_threshold",
    "prediction_inner_f1", "selected_f2_threshold", "prediction_inner_f2",
    "initialization_fingerprint", "train_size", "test_size",
)
PROBABILITY_FOLD_COLUMNS = (
    "outer_repeat", "outer_fold", "model", "framework", "roc_auc", "pr_auc",
    "log_loss", "brier_score", "fit_duration_seconds", "predict_duration_seconds",
    "number_of_parameters", "final_train_loss",
)
THRESHOLD_FOLD_COLUMNS = (
    "outer_repeat", "outer_fold", "model", "policy", "threshold", "accuracy",
    "balanced_accuracy", "precision", "recall", "specificity", "f1", "f2",
    "predicted_positive_share", "tn", "fp", "fn", "tp",
)
SUMMARY_COLUMNS = (
    "model", "policy", "metric", "count", "mean", "std", "median", "minimum", "maximum",
)
SELECTED_THRESHOLD_COLUMNS = (
    "outer_repeat", "outer_fold", "model", "objective", "threshold", "oof_metric_value",
    "oof_precision", "oof_recall", "oof_f1", "oof_f2", "oof_balanced_accuracy",
    "number_of_candidates",
)
PAIRED_COLUMNS = (
    "scope", "policy", "reference_model", "candidate_model", "metric", "count",
    "paired_differences", "zero_difference_count", "zero_difference_share",
    "mean_difference", "std_difference", "ci_lower", "ci_upper",
)
COEFFICIENT_COLUMNS = (
    "model", "outer_repeat", "outer_fold", "feature_name", "coefficient",
)
COEFFICIENT_STABILITY_COLUMNS = (
    "model", "feature_name", "count", "mean_coefficient", "std_coefficient",
    "median_coefficient", "mean_absolute_coefficient", "sign_positive_share",
    "sign_negative_share",
)


@dataclass(frozen=True)
class OuterPrediction:
    """Store outer prediction values."""
    outer_repeat: int
    outer_fold: int
    original_sample_index: int
    model_name: str
    target: int
    probability_malignant: float
    prediction_default_0_5: int
    selected_f1_threshold: float
    prediction_inner_f1: int
    selected_f2_threshold: float
    prediction_inner_f2: int
    initialization_fingerprint: str
    train_size: int
    test_size: int

    def to_row(self):
        values = asdict(self)
        values["model"] = values.pop("model_name")
        return {column: values[column] for column in OUTER_PREDICTION_COLUMNS}


@dataclass(frozen=True)
class ProbabilityFoldMetric:
    """Store probability fold metric values."""
    outer_repeat: int
    outer_fold: int
    model_name: str
    framework: str
    roc_auc: float
    pr_auc: float
    log_loss: float
    brier_score: float
    fit_duration_seconds: float
    predict_duration_seconds: float
    number_of_parameters: int
    final_train_loss: float | None

    def to_row(self):
        values = asdict(self)
        values["model"] = values.pop("model_name")
        return {column: values[column] for column in PROBABILITY_FOLD_COLUMNS}


@dataclass(frozen=True)
class ThresholdFoldMetric:
    """Store threshold fold metric values."""
    outer_repeat: int
    outer_fold: int
    model_name: str
    policy: str
    threshold: float
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    specificity: float
    f1: float
    f2: float
    predicted_positive_share: float
    tn: int
    fp: int
    fn: int
    tp: int

    def to_row(self):
        values = asdict(self)
        values["model"] = values.pop("model_name")
        return {column: values[column] for column in THRESHOLD_FOLD_COLUMNS}


@dataclass(frozen=True)
class MetricSummary:
    """Store metric summary values."""
    model_name: str
    policy: str
    metric: str
    count: int
    mean: float
    std: float
    median: float
    minimum: float
    maximum: float

    def to_row(self):
        values = asdict(self)
        values["model"] = values.pop("model_name")
        return {column: values[column] for column in SUMMARY_COLUMNS}


@dataclass(frozen=True)
class SelectedThreshold:
    """Store selected threshold values."""
    outer_repeat: int
    outer_fold: int
    model_name: str
    objective: str
    threshold: float
    oof_metric_value: float
    oof_precision: float
    oof_recall: float
    oof_f1: float
    oof_f2: float
    oof_balanced_accuracy: float
    number_of_candidates: int

    def to_row(self):
        values = asdict(self)
        values["model"] = values.pop("model_name")
        return {column: values[column] for column in SELECTED_THRESHOLD_COLUMNS}


@dataclass(frozen=True)
class PairedComparison:
    """Store paired comparison values."""
    scope: str
    policy: str
    reference_model: str
    candidate_model: str
    metric: str
    count: int
    paired_differences: tuple[float, ...]
    zero_difference_count: int
    zero_difference_share: float
    mean_difference: float
    std_difference: float
    ci_lower: float
    ci_upper: float

    def to_row(self):
        values = asdict(self)
        values["paired_differences"] = json.dumps(
            self.paired_differences, separators=(",", ":")
        )
        return {column: values[column] for column in PAIRED_COLUMNS}


@dataclass(frozen=True)
class LogisticCoefficient:
    """Store logistic coefficient values."""
    model_name: str
    outer_repeat: int
    outer_fold: int
    feature_name: str
    coefficient: float

    def to_row(self):
        values = asdict(self)
        values["model"] = values.pop("model_name")
        return {column: values[column] for column in COEFFICIENT_COLUMNS}


@dataclass(frozen=True)
class CoefficientStability:
    """Store coefficient stability values."""
    model_name: str
    feature_name: str
    count: int
    mean_coefficient: float
    std_coefficient: float
    median_coefficient: float
    mean_absolute_coefficient: float
    sign_positive_share: float
    sign_negative_share: float

    def to_row(self):
        values = asdict(self)
        values["model"] = values.pop("model_name")
        return {column: values[column] for column in COEFFICIENT_STABILITY_COLUMNS}


@dataclass(frozen=True)
class ProtocolAuditRecord:
    """Store protocol audit record values."""
    stage: str
    outer_repeat: int
    outer_fold: int
    inner_fold: int | None
    fit_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    scaler_fit_indices: tuple[int, ...]
    oof_complete: bool


@dataclass(frozen=True)
class RealDataEvaluationResult:
    """Store real data evaluation result values."""
    dataset: RealBinaryDataset
    dataset_summary: Mapping[str, object]
    feature_summary: tuple[Mapping[str, object], ...]
    outer_predictions: tuple[OuterPrediction, ...]
    probability_metrics: tuple[ProbabilityFoldMetric, ...]
    threshold_metrics: tuple[ThresholdFoldMetric, ...]
    probability_summaries: tuple[MetricSummary, ...]
    threshold_summaries: tuple[MetricSummary, ...]
    selected_thresholds: tuple[SelectedThreshold, ...]
    paired_comparisons: tuple[PairedComparison, ...]
    logistic_coefficients: tuple[LogisticCoefficient, ...]
    coefficient_stability: tuple[CoefficientStability, ...]
    protocol_audit: tuple[ProtocolAuditRecord, ...]
    metadata: Mapping[str, object]


def fixed_real_model_configurations(
    *, mlp_configuration=None, logistic_configuration=None
):
    """Return fixed real model configurations."""
    logistic = {
        "learning_rate": 0.05,
        "epochs": 2000,
        "batch_size": 32,
        "l2_strength": 1e-3,
        "momentum": 0.0,
        "shuffle": True,
        "warm_start": False,
    }
    logistic.update({} if logistic_configuration is None else dict(logistic_configuration))
    mlp = {
        "hidden_units": 16,
        "activation": "tanh",
        "learning_rate": 0.05,
        "max_epochs": 1000,
        "batch_size": 32,
        "l2_strength": 1e-4,
        "shuffle": True,
        "warm_start": False,
    }
    mlp.update({} if mlp_configuration is None else dict(mlp_configuration))
    return {
        "prior_dummy": {"strategy": "prior"},
        "custom_logistic": logistic,
        "sklearn_logistic": {
            "solver": "lbfgs", "C": 1.0, "max_iter": 5000, "class_weight": None
        },
        "numpy_mlp": mlp,
        "torch_mlp": mlp,
    }


def _seed(*parts):
    return int(
        np.random.SeedSequence([DEFAULT_OUTER_SEED, *map(int, parts)]).generate_state(
            1, dtype=np.uint32
        )[0]
    )


def _initial_mlp_state(configuration, seed, n_features):
    model = MLPBinaryClassifierFromScratch(**dict(configuration), random_state=seed)
    model._initialize_parameters(n_features)
    return numpy_parameter_state(model)


def _state_fingerprint(state):
    import hashlib

    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode("utf-8"))
        digest.update(np.asarray(state[name], dtype=np.float64).tobytes())
    return digest.hexdigest()


def _build_models(configurations, *, logistic_seed, mlp_seed, n_features):
    initial_state = _initial_mlp_state(
        configurations["numpy_mlp"], mlp_seed, n_features
    )
    fingerprint = _state_fingerprint(initial_state)
    custom_logistic_configuration = dict(configurations["custom_logistic"])
    if custom_logistic_configuration.pop("shuffle") is not True:
        raise ValueError("custom logistic always uses deterministic shuffling")
    models = {
        "prior_dummy": DummyClassifier(**configurations["prior_dummy"]),
        "custom_logistic": LogisticRegressionFromScratch(
            **custom_logistic_configuration, random_state=logistic_seed
        ),
        "sklearn_logistic": LogisticRegression(
            **configurations["sklearn_logistic"]
        ),
        "numpy_mlp": MLPBinaryClassifierFromScratch(
            **configurations["numpy_mlp"], random_state=mlp_seed
        ),
        "torch_mlp": TorchMLPBinaryClassifier(
            **configurations["torch_mlp"], random_state=mlp_seed
        )._set_initial_parameter_state(initial_state),
    }
    fingerprints = {name: "" for name in MODEL_NAMES}
    fingerprints["numpy_mlp"] = fingerprint
    fingerprints["torch_mlp"] = fingerprint
    return models, fingerprints


def _probability(model, features):
    matrix = np.asarray(model.predict_proba(features), dtype=np.float64)
    if matrix.shape != (len(features), 2):
        raise ValueError("predict_proba must return (n_samples, 2)")
    result = np.array(matrix[:, 1], dtype=np.float64, copy=True)
    if not np.all(np.isfinite(result)) or np.any((result < 0.0) | (result > 1.0)):
        raise ValueError("model returned invalid probabilities")
    return result


def _parameter_count(model):
    if hasattr(model, "number_of_parameters_"):
        return int(model.number_of_parameters_)
    if hasattr(model, "weights_"):
        return int(model.weights_.size + 1)
    if hasattr(model, "coef_"):
        return int(model.coef_.size + model.intercept_.size)
    return 0


def _final_loss(model):
    history = getattr(model, "history_", None)
    if not history or not history.get("train_loss"):
        return None
    return float(history["train_loss"][-1])


def _threshold_metric(repeat, fold, model, policy, threshold, targets, probabilities):
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(targets, predictions)
    return ThresholdFoldMetric(
        outer_repeat=repeat,
        outer_fold=fold,
        model_name=model,
        policy=policy,
        threshold=float(threshold),
        accuracy=accuracy_score(targets, predictions),
        balanced_accuracy=balanced_accuracy_score(targets, predictions),
        precision=precision_score(targets, predictions),
        recall=recall_score(targets, predictions),
        specificity=specificity_score(targets, predictions),
        f1=f1_score(targets, predictions),
        f2=fbeta_score_from_scratch(targets, predictions, beta=2.0),
        predicted_positive_share=float(np.mean(predictions == 1)),
        tn=int(matrix[0, 0]), fp=int(matrix[0, 1]),
        fn=int(matrix[1, 0]), tp=int(matrix[1, 1]),
    )


def _summary(model_name, policy, metric, values):
    array = np.asarray(values, dtype=np.float64)
    return MetricSummary(
        model_name=model_name, policy=policy, metric=metric, count=len(array),
        mean=float(np.mean(array)), std=float(np.std(array)),
        median=float(np.median(array)), minimum=float(np.min(array)),
        maximum=float(np.max(array)),
    )


def _aggregate_probability(rows):
    output = []
    for model in MODEL_NAMES:
        selected = [row for row in rows if row.model_name == model]
        for metric in PROBABILITY_METRICS:
            output.append(_summary(model, "", metric, [getattr(row, metric) for row in selected]))
    return tuple(output)


def _aggregate_threshold(rows):
    output = []
    for model in MODEL_NAMES:
        for policy in THRESHOLD_POLICIES:
            selected = [
                row for row in rows if row.model_name == model and row.policy == policy
            ]
            for metric in THRESHOLD_METRICS:
                output.append(
                    _summary(model, policy, metric, [getattr(row, metric) for row in selected])
                )
    return tuple(output)


COMPARISON_PAIRS = (
    ("sklearn_logistic", "custom_logistic"),
    ("custom_logistic", "numpy_mlp"),
    ("custom_logistic", "torch_mlp"),
    ("numpy_mlp", "torch_mlp"),
    ("sklearn_logistic", "numpy_mlp"),
    ("sklearn_logistic", "torch_mlp"),
)


def _paired_comparisons(probability_rows, threshold_rows, resamples):
    comparisons = []
    comparison_index = 0
    for reference, candidate in COMPARISON_PAIRS:
        for metric in PROBABILITY_METRICS:
            reference_index = {
                (row.outer_repeat, row.outer_fold): getattr(row, metric)
                for row in probability_rows if row.model_name == reference
            }
            candidate_index = {
                (row.outer_repeat, row.outer_fold): getattr(row, metric)
                for row in probability_rows if row.model_name == candidate
            }
            keys = sorted(set(reference_index) & set(candidate_index))
            differences = np.array(
                [candidate_index[key] - reference_index[key] for key in keys]
            )
            ci = bootstrap_confidence_interval(
                differences, random_state=_seed(90, comparison_index), resamples=resamples
            )
            comparisons.append(PairedComparison(
                "probability", "", reference, candidate, metric, len(keys),
                tuple(float(value) for value in differences),
                int(np.count_nonzero(differences == 0.0)),
                float(np.mean(differences == 0.0)), float(np.mean(differences)),
                float(np.std(differences)), ci[0], ci[1]
            ))
            comparison_index += 1
        for policy in THRESHOLD_POLICIES:
            for metric in ("balanced_accuracy", "precision", "recall", "f1", "f2", "specificity"):
                reference_index = {
                    (row.outer_repeat, row.outer_fold): getattr(row, metric)
                    for row in threshold_rows
                    if row.model_name == reference and row.policy == policy
                }
                candidate_index = {
                    (row.outer_repeat, row.outer_fold): getattr(row, metric)
                    for row in threshold_rows
                    if row.model_name == candidate and row.policy == policy
                }
                keys = sorted(set(reference_index) & set(candidate_index))
                differences = np.array(
                    [candidate_index[key] - reference_index[key] for key in keys]
                )
                ci = bootstrap_confidence_interval(
                    differences,
                    random_state=_seed(91, comparison_index),
                    resamples=resamples,
                )
                comparisons.append(PairedComparison(
                    "threshold", policy, reference, candidate, metric, len(keys),
                    tuple(float(value) for value in differences),
                    int(np.count_nonzero(differences == 0.0)),
                    float(np.mean(differences == 0.0)), float(np.mean(differences)),
                    float(np.std(differences)), ci[0], ci[1]
                ))
                comparison_index += 1
    return tuple(comparisons)


def _dataset_audit(dataset):
    features = dataset.features
    duplicate_count = int(len(features) - len(np.unique(features, axis=0)))
    positive = int(np.count_nonzero(dataset.targets == 1))
    negative = int(np.count_nonzero(dataset.targets == 0))
    summary = {
        "dataset_name": dataset.dataset_name,
        "source_name": dataset.source_name,
        "sample_count": len(features),
        "feature_count": features.shape[1],
        "negative_benign_count": negative,
        "positive_malignant_count": positive,
        "negative_benign_share": negative / len(features),
        "positive_malignant_share": positive / len(features),
        "missing_value_count": int(np.count_nonzero(np.isnan(features))),
        "infinite_value_count": int(np.count_nonzero(np.isinf(features))),
        "exact_duplicate_row_count": duplicate_count,
        "original_target_mapping": "0=malignant;1=benign",
        "project_target_mapping": "0=benign;1=malignant",
    }
    feature_summary = tuple(
        {
            "feature_name": name,
            "minimum": float(np.min(features[:, index])),
            "maximum": float(np.max(features[:, index])),
            "mean": float(np.mean(features[:, index])),
            "population_std": float(np.std(features[:, index])),
            "median": float(np.median(features[:, index])),
        }
        for index, name in enumerate(dataset.feature_names)
    )
    return summary, feature_summary


def _coefficient_stability(rows, feature_names):
    output = []
    for model in ("custom_logistic", "sklearn_logistic"):
        for feature_name in feature_names:
            values = np.asarray([
                row.coefficient for row in rows
                if row.model_name == model and row.feature_name == feature_name
            ])
            output.append(CoefficientStability(
                model, feature_name, len(values), float(np.mean(values)),
                float(np.std(values)), float(np.median(values)),
                float(np.mean(np.abs(values))), float(np.mean(values > 0)),
                float(np.mean(values < 0)),
            ))
    return tuple(output)


def run_real_data_evaluation(
    *,
    outer_splits=5,
    outer_repeats=3,
    inner_splits=3,
    bootstrap_resamples=10_000,
    mlp_configuration: Mapping[str, object] | None = None,
    logistic_configuration: Mapping[str, object] | None = None,
):
    """Run real data evaluation."""
    for name, value in (
        ("outer_splits", outer_splits), ("outer_repeats", outer_repeats),
        ("inner_splits", inner_splits), ("bootstrap_resamples", bootstrap_resamples),
    ):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
        if value <= 0 or (name in {"outer_splits", "inner_splits"} and value < 2):
            raise ValueError(f"{name} has an invalid value")

    dataset = load_breast_cancer_dataset()
    configurations = fixed_real_model_configurations(
        mlp_configuration=mlp_configuration,
        logistic_configuration=logistic_configuration,
    )
    outer_splitter = RepeatedStratifiedKFold(
        n_splits=outer_splits,
        n_repeats=outer_repeats,
        random_state=DEFAULT_OUTER_SEED,
    )
    predictions, probability_rows, threshold_rows = [], [], []
    selected_rows, coefficients, audits = [], [], []
    for outer_index, (outer_train, outer_test) in enumerate(
        outer_splitter.split(dataset.features, dataset.targets)
    ):
        repeat = outer_index // outer_splits
        fold = outer_index % outer_splits
        inner_seed = _seed(1, repeat, fold)
        inner_splitter = StratifiedKFold(
            n_splits=inner_splits, shuffle=True, random_state=inner_seed
        )
        inner_partitions = list(
            inner_splitter.split(dataset.features[outer_train], dataset.targets[outer_train])
        )
        oof_probabilities = {
            model: np.full(len(outer_train), np.nan, dtype=np.float64)
            for model in MODEL_NAMES
        }
        oof_counts = {model: np.zeros(len(outer_train), dtype=int) for model in MODEL_NAMES}
        for inner_fold, (inner_train_local, inner_validation_local) in enumerate(inner_partitions):
            inner_train = outer_train[inner_train_local]
            inner_validation = outer_train[inner_validation_local]
            scaler = StandardScalerFromScratch().fit(dataset.features[inner_train])
            scaled_train = scaler.transform(dataset.features[inner_train])
            scaled_validation = scaler.transform(dataset.features[inner_validation])
            models, _ = _build_models(
                configurations,
                logistic_seed=_seed(2, repeat, fold, inner_fold),
                mlp_seed=_seed(3, repeat, fold, inner_fold),
                n_features=dataset.features.shape[1],
            )
            for model_name in MODEL_NAMES:
                models[model_name].fit(scaled_train, dataset.targets[inner_train])
                oof_probabilities[model_name][inner_validation_local] = _probability(
                    models[model_name], scaled_validation
                )
                oof_counts[model_name][inner_validation_local] += 1
            audits.append(ProtocolAuditRecord(
                "inner", repeat, fold, inner_fold,
                tuple(int(value) for value in inner_train),
                tuple(int(value) for value in inner_validation),
                tuple(int(value) for value in outer_test),
                tuple(int(value) for value in inner_train), True,
            ))
        selections = {}
        for model_name in MODEL_NAMES:
            if np.any(oof_counts[model_name] != 1) or not np.all(
                np.isfinite(oof_probabilities[model_name])
            ):
                raise RuntimeError("inner OOF probabilities are incomplete")
            for objective in ("f1", "f2"):
                selection = select_probability_threshold(
                    dataset.targets[outer_train], oof_probabilities[model_name], objective=objective
                )
                selections[(model_name, objective)] = selection
                selected_rows.append(SelectedThreshold(
                    repeat, fold, model_name, objective, selection.threshold,
                    selection.metric_value, selection.precision, selection.recall,
                    selection.f1, selection.f2, selection.balanced_accuracy,
                    selection.number_of_candidates,
                ))

        outer_scaler = StandardScalerFromScratch().fit(dataset.features[outer_train])
        scaled_outer_train = outer_scaler.transform(dataset.features[outer_train])
        scaled_outer_test = outer_scaler.transform(dataset.features[outer_test])
        models, fingerprints = _build_models(
            configurations,
            logistic_seed=_seed(4, repeat, fold),
            mlp_seed=_seed(5, repeat, fold),
            n_features=dataset.features.shape[1],
        )
        audits.append(ProtocolAuditRecord(
            "outer", repeat, fold, None,
            tuple(int(value) for value in outer_train), tuple(),
            tuple(int(value) for value in outer_test),
            tuple(int(value) for value in outer_train), True,
        ))
        for model_name in MODEL_NAMES:
            fit_start = time.perf_counter()
            models[model_name].fit(scaled_outer_train, dataset.targets[outer_train])
            fit_duration = time.perf_counter() - fit_start
            predict_start = time.perf_counter()
            probabilities = _probability(models[model_name], scaled_outer_test)
            predict_duration = time.perf_counter() - predict_start
            probability_rows.append(ProbabilityFoldMetric(
                repeat, fold, model_name,
                "baseline" if model_name == "prior_dummy" else (
                    "sklearn" if model_name == "sklearn_logistic" else (
                        "torch" if model_name == "torch_mlp" else "numpy"
                    )
                ),
                roc_auc_score_from_scratch(dataset.targets[outer_test], probabilities),
                average_precision_score_from_scratch(dataset.targets[outer_test], probabilities),
                binary_log_loss(dataset.targets[outer_test], probabilities),
                brier_score(dataset.targets[outer_test], probabilities),
                float(fit_duration), float(predict_duration),
                _parameter_count(models[model_name]), _final_loss(models[model_name]),
            ))
            f1_threshold = selections[(model_name, "f1")].threshold
            f2_threshold = selections[(model_name, "f2")].threshold
            for policy, threshold in (
                ("default_0_5", 0.5),
                ("inner_oof_best_f1", f1_threshold),
                ("inner_oof_best_f2", f2_threshold),
            ):
                threshold_rows.append(_threshold_metric(
                    repeat, fold, model_name, policy, threshold,
                    dataset.targets[outer_test], probabilities,
                ))
            for local_index, sample_index in enumerate(outer_test):
                probability = float(probabilities[local_index])
                predictions.append(OuterPrediction(
                    repeat, fold, int(sample_index), model_name,
                    int(dataset.targets[sample_index]), probability,
                    int(probability >= 0.5), float(f1_threshold),
                    int(probability >= f1_threshold), float(f2_threshold),
                    int(probability >= f2_threshold), fingerprints[model_name],
                    len(outer_train), len(outer_test),
                ))
            if model_name in ("custom_logistic", "sklearn_logistic"):
                weights = (
                    models[model_name].weights_
                    if model_name == "custom_logistic"
                    else models[model_name].coef_.reshape(-1)
                )
                coefficients.extend(
                    LogisticCoefficient(model_name, repeat, fold, feature_name, float(value))
                    for feature_name, value in zip(dataset.feature_names, weights)
                )

    probability_rows = tuple(sorted(
        probability_rows, key=lambda row: (row.outer_repeat, row.outer_fold, row.model_name)
    ))
    threshold_rows = tuple(sorted(
        threshold_rows,
        key=lambda row: (row.outer_repeat, row.outer_fold, row.model_name, row.policy),
    ))
    predictions = tuple(sorted(
        predictions,
        key=lambda row: (row.outer_repeat, row.outer_fold, row.original_sample_index, row.model_name),
    ))
    selected_rows = tuple(sorted(
        selected_rows,
        key=lambda row: (row.outer_repeat, row.outer_fold, row.model_name, row.objective),
    ))
    coefficients = tuple(sorted(
        coefficients,
        key=lambda row: (row.model_name, row.outer_repeat, row.outer_fold, row.feature_name),
    ))
    dataset_summary, feature_summary = _dataset_audit(dataset)
    sample_count = int(dataset_summary["sample_count"])
    feature_count = int(dataset_summary["feature_count"])
    class_counts = {
        "benign_0": int(dataset_summary["negative_benign_count"]),
        "malignant_1": int(dataset_summary["positive_malignant_count"]),
    }
    metadata = {
        "commit_hash": _git_commit_hash(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__, "sklearn_version": sklearn.__version__,
        "torch_version": torch.__version__, "dataset_name": dataset.dataset_name,
        "source_loader": dataset.source_name,
        "original_target_mapping": {"0": "malignant", "1": "benign"},
        "project_target_mapping": {"0": "benign", "1": "malignant"},
        "positive_class": "malignant", "sample_count": sample_count,
        "feature_count": feature_count,
        "feature_names": list(dataset.feature_names),
        "class_counts": class_counts,
        "outer_cv": {"type": "RepeatedStratifiedKFold", "splits": outer_splits, "repeats": outer_repeats, "seed": DEFAULT_OUTER_SEED},
        "inner_cv": {"type": "StratifiedKFold", "splits": inner_splits, "shuffle": True},
        "seed_derivation": "np.random.SeedSequence([20240801, component identifiers])",
        "model_configurations": configurations,
        "scaler_contract": "StandardScalerFromScratch fit only on current training partition",
        "threshold_candidates": "unique-probability midpoints plus nextafter boundary candidates for all-positive/all-negative",
        "threshold_tie_breaking": "objective, recall, distance to 0.5, lower threshold",
        "probability_metrics": list(PROBABILITY_METRICS),
        "initialization_sharing": "NumPy MLP state copied to Torch for every inner and outer fit",
        "batch_order_protocol": "framework-local deterministic batch RNG",
        "bootstrap_resamples": bootstrap_resamples,
        "paired_bootstrap_seed_scheme": {
            "root_seed": DEFAULT_OUTER_SEED,
            "probability_component_tag": 90,
            "threshold_component_tag": 91,
            "row_index": "zero-based comparison_index in paired_comparisons.csv generation order",
            "derivation": "np.random.SeedSequence([root_seed, component_tag, row_index]).generate_state(1, dtype=np.uint32)[0]",
        },
        "source_paths": {"loader": "src/linear_to_neural/datasets/real.py", "evaluation": "src/linear_to_neural/real_data_evaluation.py"},
        "limitations": "educational public benchmark; not clinical diagnosis or deployment",
    }
    return RealDataEvaluationResult(
        dataset, dataset_summary, feature_summary, predictions, probability_rows,
        threshold_rows, _aggregate_probability(probability_rows),
        _aggregate_threshold(threshold_rows), selected_rows,
        _paired_comparisons(probability_rows, threshold_rows, bootstrap_resamples),
        coefficients, _coefficient_stability(coefficients, dataset.feature_names),
        tuple(audits), metadata,
    )


def _save_boxplot(groups, labels, title, ylabel, path, show, *, figsize=(10, 6)):
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=figsize)
    axis.boxplot(groups, tick_labels=labels)
    axis.set_title(title); axis.set_xlabel("Model"); axis.set_ylabel(ylabel)
    axis.tick_params(axis="x", labelrotation=30); axis.grid(axis="y", alpha=0.3)
    figure.tight_layout(); figure.savefig(path, dpi=150)
    if show: plt.show()
    plt.close(figure)


def _save_figures(result, figures, show):
    import matplotlib.pyplot as plt

    figures.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.bar(
        ["benign (0)", "malignant (1)"],
        [
            int(result.dataset_summary["negative_benign_count"]),
            int(result.dataset_summary["positive_malignant_count"]),
        ],
    )
    axis.set_title("Breast Cancer Wisconsin class distribution"); axis.set_ylabel("Samples")
    figure.tight_layout(); figure.savefig(figures / "class_distribution.png", dpi=150)
    if show: plt.show()
    plt.close(figure)

    prediction_groups = {
        model: [row for row in result.outer_predictions if row.model_name == model]
        for model in MODEL_NAMES
    }
    figure, axis = plt.subplots(figsize=(8, 6))
    for model, rows in prediction_groups.items():
        targets = np.array([row.target for row in rows]); probabilities = np.array([row.probability_malignant for row in rows])
        fpr, tpr, _ = compute_roc_curve(targets, probabilities); axis.plot(fpr, tpr, label=model)
    axis.plot([0, 1], [0, 1]); axis.set_title("ROC curves — pooled repeated outer predictions")
    axis.set_xlabel("False-positive rate"); axis.set_ylabel("True-positive rate"); axis.legend(); axis.grid(alpha=0.3)
    figure.tight_layout(); figure.savefig(figures / "roc_curve_outer_predictions.png", dpi=150)
    if show: plt.show()
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 6))
    for model, rows in prediction_groups.items():
        targets = np.array([row.target for row in rows]); probabilities = np.array([row.probability_malignant for row in rows])
        precision, recall, _ = precision_recall_curve(targets, probabilities); axis.plot(recall, precision, label=model)
    axis.set_title("Precision-recall curves — pooled repeated outer predictions")
    axis.set_xlabel("Recall"); axis.set_ylabel("Precision"); axis.legend(); axis.grid(alpha=0.3)
    figure.tight_layout(); figure.savefig(figures / "pr_curve_outer_predictions.png", dpi=150)
    if show: plt.show()
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 6))
    for model, rows in prediction_groups.items():
        targets = np.array([row.target for row in rows]); probabilities = np.array([row.probability_malignant for row in rows])
        observed, predicted = calibration_curve(targets, probabilities, n_bins=10, strategy="quantile")
        axis.plot(predicted, observed, marker="o", label=model)
    axis.plot([0, 1], [0, 1]); axis.set_title("Reliability diagram — pooled repeated outer predictions")
    axis.set_xlabel("Mean predicted malignant probability"); axis.set_ylabel("Observed malignant share"); axis.legend(); axis.grid(alpha=0.3)
    figure.tight_layout(); figure.savefig(figures / "calibration_curve_outer_predictions.png", dpi=150)
    if show: plt.show()
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 6))
    axis.hist(
        [[row.probability_malignant for row in prediction_groups[model]] for model in MODEL_NAMES],
        bins=20, label=MODEL_NAMES, histtype="step"
    )
    axis.set_title("Predicted malignant probability distribution"); axis.set_xlabel("P(malignant)"); axis.set_ylabel("Repeated outer predictions"); axis.legend()
    figure.tight_layout(); figure.savefig(figures / "probability_distribution_by_model.png", dpi=150)
    if show: plt.show()
    plt.close(figure)

    for metric, filename in (
        ("roc_auc", "roc_auc_by_model.png"), ("pr_auc", "pr_auc_by_model.png"),
        ("log_loss", "log_loss_by_model.png"), ("brier_score", "brier_score_by_model.png"),
    ):
        _save_boxplot(
            [[getattr(row, metric) for row in result.probability_metrics if row.model_name == model] for model in MODEL_NAMES],
            list(MODEL_NAMES), f"Outer-fold {metric.replace('_', ' ')}", metric.replace("_", " "),
            figures / filename, show,
        )

    for metric, filename, title in (
        ("f1", "f1_default_vs_inner_threshold.png", "F1: default versus inner-selected threshold"),
        ("recall", "recall_default_vs_f1_vs_f2.png", "Recall by threshold policy"),
    ):
        labels, groups = [], []
        model_labels = {
            "prior_dummy": "prior", "custom_logistic": "custom LR",
            "sklearn_logistic": "sklearn LR", "numpy_mlp": "NumPy MLP",
            "torch_mlp": "Torch MLP",
        }
        policy_labels = {
            "default_0_5": "0.5", "inner_oof_best_f1": "inner F1",
            "inner_oof_best_f2": "inner F2",
        }
        for model in MODEL_NAMES:
            for policy in THRESHOLD_POLICIES:
                labels.append(f"{model_labels[model]}\n{policy_labels[policy]}")
                groups.append([getattr(row, metric) for row in result.threshold_metrics if row.model_name == model and row.policy == policy])
        _save_boxplot(
            groups, labels, title, metric, figures / filename, show,
            figsize=(14, 6),
        )

    for objective in ("f1", "f2"):
        _save_boxplot(
            [[row.threshold for row in result.selected_thresholds if row.model_name == model and row.objective == objective] for model in MODEL_NAMES],
            list(MODEL_NAMES), f"Inner-OOF best {objective.upper()} threshold distribution", "Threshold",
            figures / f"selected_{objective}_threshold_distribution.png", show,
        )

    strongest = sorted(
        [row for row in result.coefficient_stability if row.model_name == "custom_logistic"],
        key=lambda row: row.mean_absolute_coefficient, reverse=True,
    )[:15]
    figure, axis = plt.subplots(figsize=(10, 7))
    axis.barh([row.feature_name for row in strongest], [row.mean_absolute_coefficient for row in strongest])
    axis.set_title("Custom logistic coefficient stability (standardized features)")
    axis.set_xlabel("Mean absolute coefficient"); axis.invert_yaxis(); figure.tight_layout()
    figure.savefig(figures / "logistic_coefficient_stability.png", dpi=150)
    if show: plt.show()
    plt.close(figure)

    for model in ("custom_logistic", "numpy_mlp", "torch_mlp"):
        rows = prediction_groups[model]
        for policy, prediction_name in (
            ("default_0_5", "prediction_default_0_5"),
            ("inner_oof_best_f1", "prediction_inner_f1"),
            ("inner_oof_best_f2", "prediction_inner_f2"),
        ):
            matrix = confusion_matrix(
                np.array([row.target for row in rows]),
                np.array([getattr(row, prediction_name) for row in rows]),
            )
            figure, axis = plt.subplots(figsize=(6, 5)); axis.imshow(matrix)
            for i in range(2):
                for j in range(2): axis.text(j, i, str(matrix[i, j]), ha="center", va="center")
            axis.set_title(f"Aggregated repeated-CV predictions — {model} — {policy}")
            axis.set_xlabel("Predicted class"); axis.set_ylabel("True class")
            axis.set_xticks([0, 1]); axis.set_yticks([0, 1]); figure.tight_layout()
            figure.savefig(figures / f"confusion_matrix_{model}_{policy}.png", dpi=150)
            if show: plt.show()
            plt.close(figure)


def save_real_data_results(result, output_dir, *, create_plots=True, show=False):
    """Save real data results."""
    output = Path(output_dir); tables = output / "tables"; tables.mkdir(parents=True, exist_ok=True)
    dataset_columns = tuple(result.dataset_summary.keys())
    _write_csv(tables / "dataset_summary.csv", dataset_columns, [result.dataset_summary])
    feature_columns = ("feature_name", "minimum", "maximum", "mean", "population_std", "median")
    _write_csv(tables / "feature_summary.csv", feature_columns, result.feature_summary)
    _write_csv(tables / "outer_predictions.csv", OUTER_PREDICTION_COLUMNS, (row.to_row() for row in result.outer_predictions))
    _write_csv(tables / "per_fold_probability_metrics.csv", PROBABILITY_FOLD_COLUMNS, (row.to_row() for row in result.probability_metrics))
    _write_csv(tables / "per_fold_threshold_metrics.csv", THRESHOLD_FOLD_COLUMNS, (row.to_row() for row in result.threshold_metrics))
    _write_csv(tables / "probability_metric_summary.csv", SUMMARY_COLUMNS, (row.to_row() for row in result.probability_summaries))
    _write_csv(tables / "threshold_metric_summary.csv", SUMMARY_COLUMNS, (row.to_row() for row in result.threshold_summaries))
    _write_csv(tables / "selected_thresholds.csv", SELECTED_THRESHOLD_COLUMNS, (row.to_row() for row in result.selected_thresholds))
    _write_csv(tables / "paired_comparisons.csv", PAIRED_COLUMNS, (row.to_row() for row in result.paired_comparisons))
    _write_csv(tables / "logistic_coefficients.csv", COEFFICIENT_COLUMNS, (row.to_row() for row in result.logistic_coefficients))
    _write_csv(tables / "logistic_coefficient_stability.csv", COEFFICIENT_STABILITY_COLUMNS, (row.to_row() for row in result.coefficient_stability))
    with (tables / "experiment_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(result.metadata, handle, ensure_ascii=False, sort_keys=True, indent=2); handle.write("\n")
    if create_plots: _save_figures(result, output / "figures", show)


__all__ = [
    "MODEL_NAMES", "REQUIRED_TABLE_FILENAMES", "RealDataEvaluationResult",
    "fixed_real_model_configurations", "run_real_data_evaluation", "save_real_data_results",
]
