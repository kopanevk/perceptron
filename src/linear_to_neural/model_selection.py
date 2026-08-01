from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np

from .metrics import accuracy_score
from .models import LogisticRegressionFromScratch
from .preprocessing import StandardScalerFromScratch


Metric = Callable[[np.ndarray, np.ndarray], float]
Direction = Literal["maximize", "minimize"]


@dataclass(frozen=True)
class ModelConfiguration:
    """Store model configuration values."""
    model_class: type = LogisticRegressionFromScratch
    learning_rate: float = 0.1
    batch_size: int = 32
    epochs: int = 100
    l2_strength: float = 0.0
    momentum: float = 0.0
    random_state: int | None = None
    warm_start: bool = False


@dataclass(frozen=True)
class TrainTestSplit:
    """Store train test split values."""
    train_features: np.ndarray
    test_features: np.ndarray
    train_targets: np.ndarray
    test_targets: np.ndarray
    train_indices: np.ndarray
    test_indices: np.ndarray


@dataclass(frozen=True)
class CrossValidationResult:
    """Store cross validation result values."""
    configuration: ModelConfiguration
    fold_metrics: tuple[float, ...]
    mean_metric: float
    std_metric: float


@dataclass(frozen=True)
class ModelSelectionResult:
    """Store model selection result values."""
    best_configuration: ModelConfiguration
    best_result: CrossValidationResult
    results: tuple[CrossValidationResult, ...]
    direction: Direction


@dataclass(frozen=True)
class FittedConfiguration:
    """Store fitted configuration values."""
    configuration: ModelConfiguration
    scaler: StandardScalerFromScratch
    model: object


@dataclass(frozen=True)
class EvaluationProtocolResult:
    """Store evaluation protocol result values."""
    selection: ModelSelectionResult
    fitted_configuration: FittedConfiguration
    train_metric: float
    test_metric: float


def _validate_dataset(features, targets):
    feature_array = np.asarray(features)
    target_array = np.asarray(targets)
    if feature_array.ndim != 2:
        raise ValueError("features must be a two-dimensional array")
    if target_array.ndim != 1:
        raise ValueError("targets must be a one-dimensional array")
    if len(feature_array) == 0 or feature_array.shape[1] == 0:
        raise ValueError("features and targets must not be empty")
    if len(feature_array) != len(target_array):
        raise ValueError("features and targets must have the same number of samples")
    if not np.issubdtype(feature_array.dtype, np.number):
        raise ValueError("features must contain numeric values")
    if not np.issubdtype(target_array.dtype, np.number):
        raise ValueError("targets must contain numeric labels")
    if not np.all(np.isfinite(feature_array)):
        raise ValueError("features must contain only finite values")
    if not np.all(np.isfinite(target_array)):
        raise ValueError("targets must contain only finite values")
    if not np.all(np.isin(target_array, [0, 1])):
        raise ValueError("targets must contain only labels 0 and 1")
    if np.unique(target_array).size != 2:
        raise ValueError("targets must contain both classes 0 and 1")
    return feature_array, target_array.astype(int, copy=False)


def stratified_train_test_split(
    features,
    targets,
    test_size=0.3,
    random_state=42,
):
    """Create a reproducible outer split without scaling either partition."""
    feature_array, target_array = _validate_dataset(features, targets)
    if not isinstance(test_size, (float, np.floating)) or not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be a float strictly between 0 and 1")

    rng = np.random.default_rng(random_state)
    train_indices = []
    test_indices = []
    for label in np.unique(target_array):
        class_indices = np.flatnonzero(target_array == label)
        if class_indices.size < 2:
            raise ValueError("each class needs at least two samples for an outer split")
        shuffled = class_indices.copy()
        rng.shuffle(shuffled)
        test_count = int(round(class_indices.size * float(test_size)))
        test_count = min(max(test_count, 1), class_indices.size - 1)
        test_indices.extend(shuffled[:test_count])
        train_indices.extend(shuffled[test_count:])

    train_indices = np.asarray(train_indices, dtype=int)
    test_indices = np.asarray(test_indices, dtype=int)
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return TrainTestSplit(
        train_features=feature_array[train_indices],
        test_features=feature_array[test_indices],
        train_targets=target_array[train_indices],
        test_targets=target_array[test_indices],
        train_indices=train_indices,
        test_indices=test_indices,
    )


def stratified_k_fold(targets, n_splits=5, random_state=42):
    """Create stratified k fold."""
    target_array = np.asarray(targets)
    if target_array.ndim != 1 or target_array.size == 0:
        raise ValueError("targets must be a non-empty one-dimensional array")
    if not isinstance(n_splits, int) or isinstance(n_splits, bool) or n_splits < 2:
        raise ValueError("n_splits must be an integer of at least 2")
    classes, counts = np.unique(target_array, return_counts=True)
    if classes.size < 2:
        raise ValueError("targets must contain at least two classes")
    if np.any(counts < n_splits):
        raise ValueError("every class must contain at least n_splits samples")

    rng = np.random.default_rng(random_state)
    validation_by_fold = [[] for _ in range(n_splits)]
    for label in classes:
        class_indices = np.flatnonzero(target_array == label)
        rng.shuffle(class_indices)
        for fold_index, indices in enumerate(np.array_split(class_indices, n_splits)):
            validation_by_fold[fold_index].extend(indices.tolist())

    all_indices = np.arange(target_array.size)
    result = []
    for validation_indices in validation_by_fold:
        validation_indices = np.asarray(validation_indices, dtype=int)
        rng.shuffle(validation_indices)
        validation_mask = np.zeros(target_array.size, dtype=bool)
        validation_mask[validation_indices] = True
        result.append((all_indices[~validation_mask], validation_indices))
    return tuple(result)


def _model_seed(configuration, fallback_seed):
    if configuration.random_state is not None:
        return configuration.random_state
    return fallback_seed


def _new_model(configuration, random_state):
    return configuration.model_class(
        learning_rate=configuration.learning_rate,
        epochs=configuration.epochs,
        batch_size=configuration.batch_size,
        l2_strength=configuration.l2_strength,
        momentum=configuration.momentum,
        random_state=random_state,
        warm_start=configuration.warm_start,
    )


def cross_validate_configuration(
    features,
    targets,
    configuration,
    folds=5,
    random_state=42,
    metric: Metric = accuracy_score,
):
    """Cross-validate validate configuration."""
    feature_array, target_array = _validate_dataset(features, targets)
    fold_indices = stratified_k_fold(
        target_array, n_splits=folds, random_state=random_state
    )
    fold_metrics = []

    for fold_index, (train_indices, validation_indices) in enumerate(fold_indices):
        scaler = StandardScalerFromScratch()
        fold_train = scaler.fit_transform(feature_array[train_indices])
        fold_validation = scaler.transform(feature_array[validation_indices])
        fallback_seed = None if random_state is None else random_state + fold_index
        model = _new_model(
            configuration,
            _model_seed(configuration, fallback_seed),
        )
        model.fit(
            fold_train,
            target_array[train_indices],
            validation_data=(fold_validation, target_array[validation_indices]),
        )
        predictions = model.predict(fold_validation)
        fold_metrics.append(
            float(metric(target_array[validation_indices], predictions))
        )

    fold_metrics = tuple(fold_metrics)
    return CrossValidationResult(
        configuration=configuration,
        fold_metrics=fold_metrics,
        mean_metric=float(np.mean(fold_metrics)),
        std_metric=float(np.std(fold_metrics)),
    )


def select_best_configuration(
    features,
    targets,
    configurations,
    folds=5,
    random_state=42,
    metric: Metric = accuracy_score,
    direction: Direction = "maximize",
):
    """Select best configuration."""
    configurations = tuple(configurations)
    if not configurations:
        raise ValueError("configurations must not be empty")
    if direction not in ("maximize", "minimize"):
        raise ValueError("direction must be 'maximize' or 'minimize'")

    results = tuple(
        cross_validate_configuration(
            features,
            targets,
            configuration,
            folds=folds,
            random_state=random_state,
            metric=metric,
        )
        for configuration in configurations
    )
    best_result = results[0]
    for result in results[1:]:
        is_better = (
            result.mean_metric > best_result.mean_metric
            if direction == "maximize"
            else result.mean_metric < best_result.mean_metric
        )
        same_mean_lower_std = (
            result.mean_metric == best_result.mean_metric
            and result.std_metric < best_result.std_metric
        )
        if is_better or same_mean_lower_std:
            best_result = result
    return ModelSelectionResult(
        best_configuration=best_result.configuration,
        best_result=best_result,
        results=results,
        direction=direction,
    )


def fit_final_configuration(features, targets, configuration, random_state=42):
    """Fit final configuration."""
    feature_array, target_array = _validate_dataset(features, targets)
    scaler = StandardScalerFromScratch()
    scaled_features = scaler.fit_transform(feature_array)
    model = _new_model(
        configuration,
        _model_seed(configuration, random_state),
    )
    model.fit(scaled_features, target_array)
    return FittedConfiguration(configuration, scaler, model)


def evaluate_fitted_configuration(
    fitted_configuration,
    features,
    targets,
    metric: Metric = accuracy_score,
):
    """Evaluate fitted configuration."""
    feature_array, target_array = _validate_dataset(features, targets)
    scaled_features = fitted_configuration.scaler.transform(feature_array)
    predictions = fitted_configuration.model.predict(scaled_features)
    return float(metric(target_array, predictions))


def run_evaluation_protocol(
    split,
    configurations,
    folds=5,
    random_state=42,
    metric: Metric = accuracy_score,
    direction: Direction = "maximize",
):
    """Run evaluation protocol."""
    selection = select_best_configuration(
        split.train_features,
        split.train_targets,
        configurations,
        folds=folds,
        random_state=random_state,
        metric=metric,
        direction=direction,
    )
    fitted = fit_final_configuration(
        split.train_features,
        split.train_targets,
        selection.best_configuration,
        random_state=random_state,
    )
    train_metric = evaluate_fitted_configuration(
        fitted, split.train_features, split.train_targets, metric=metric
    )
    test_metric = evaluate_fitted_configuration(
        fitted, split.test_features, split.test_targets, metric=metric
    )
    return EvaluationProtocolResult(selection, fitted, train_metric, test_metric)
