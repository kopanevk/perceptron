from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np

from metrics import accuracy_score
from perceptron import SingleLayerPerceptron
from preprocessing import StandardScalerFromScratch


Metric = Callable[[np.ndarray, np.ndarray], float]
Direction = Literal["maximize", "minimize"]


@dataclass(frozen=True)
class ModelConfiguration:
    learning_rate: float = 0.1
    batch_size: int = 32
    epochs: int = 100
    init_type: str = "small_random"
    loss_type: str = "bce"
    l2_lambda: float = 0.0
    use_momentum: bool = False
    beta: float = 0.9


@dataclass(frozen=True)
class TrainTestSplit:
    train_features: np.ndarray
    test_features: np.ndarray
    train_targets: np.ndarray
    test_targets: np.ndarray
    train_indices: np.ndarray
    test_indices: np.ndarray


@dataclass(frozen=True)
class CrossValidationResult:
    configuration: ModelConfiguration
    fold_metrics: tuple[float, ...]
    mean_metric: float
    std_metric: float


@dataclass(frozen=True)
class ModelSelectionResult:
    best_configuration: ModelConfiguration
    best_result: CrossValidationResult
    results: tuple[CrossValidationResult, ...]
    direction: Direction


@dataclass(frozen=True)
class FittedConfiguration:
    configuration: ModelConfiguration
    scaler: StandardScalerFromScratch
    model: SingleLayerPerceptron


@dataclass(frozen=True)
class EvaluationProtocolResult:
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
    if not np.all(np.isfinite(feature_array)):
        raise ValueError("features must contain only finite values")
    if not np.all(np.isfinite(target_array)):
        raise ValueError("targets must contain only finite values")
    if np.unique(target_array).size < 2:
        raise ValueError("targets must contain at least two classes")

    return feature_array, target_array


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
    """Return ``(train_indices, validation_indices)`` for stratified K-fold."""
    target_array = np.asarray(targets)
    if target_array.ndim != 1 or target_array.size == 0:
        raise ValueError("targets must be a non-empty one-dimensional array")
    if not isinstance(n_splits, int) or n_splits < 2:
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
    folds = []
    for validation_indices in validation_by_fold:
        validation_indices = np.asarray(validation_indices, dtype=int)
        rng.shuffle(validation_indices)
        is_validation = np.zeros(target_array.size, dtype=bool)
        is_validation[validation_indices] = True
        train_indices = all_indices[~is_validation]
        folds.append((train_indices, validation_indices))

    return tuple(folds)


def _targets_for_loss(targets, loss_type):
    if loss_type == "hinge":
        return np.where(np.asarray(targets) == 0, -1, 1)
    return np.asarray(targets)


def _new_model(configuration, n_features, random_state):
    return SingleLayerPerceptron(
        n_features=n_features,
        random_state=random_state,
        init_type=configuration.init_type,
        loss_type=configuration.loss_type,
        l2_lambda=configuration.l2_lambda,
    )


def _fit_model(
    model,
    train_features,
    train_targets,
    configuration,
    validation_features=None,
    validation_targets=None,
):
    model.fit(
        train_features,
        train_targets,
        validation_features,
        validation_targets,
        epochs=configuration.epochs,
        lr=configuration.learning_rate,
        batch_size=configuration.batch_size,
        use_momentum=configuration.use_momentum,
        beta=configuration.beta,
    )


def cross_validate_configuration(
    features,
    targets,
    configuration,
    folds=5,
    random_state=42,
    metric: Metric = accuracy_score,
):
    """Evaluate one configuration with a fresh scaler and model per fold."""
    feature_array, target_array = _validate_dataset(features, targets)
    fold_indices = stratified_k_fold(
        target_array, n_splits=folds, random_state=random_state
    )
    fold_metrics = []

    for fold_index, (train_indices, validation_indices) in enumerate(fold_indices):
        scaler = StandardScalerFromScratch()
        fold_train = scaler.fit_transform(feature_array[train_indices])
        fold_validation = scaler.transform(feature_array[validation_indices])

        train_targets = _targets_for_loss(
            target_array[train_indices], configuration.loss_type
        )
        validation_targets = _targets_for_loss(
            target_array[validation_indices], configuration.loss_type
        )
        model = _new_model(
            configuration,
            n_features=feature_array.shape[1],
            random_state=random_state + fold_index,
        )
        _fit_model(
            model,
            fold_train,
            train_targets,
            configuration,
            validation_features=fold_validation,
            validation_targets=validation_targets,
        )
        predictions = model.predict(fold_validation)
        fold_metrics.append(float(metric(validation_targets, predictions)))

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
    """Select by CV mean, then lower std, then original configuration order."""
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


def fit_final_configuration(
    features,
    targets,
    configuration,
    random_state=42,
):
    """Fit a fresh scaler and model on the complete outer-train partition."""
    feature_array, target_array = _validate_dataset(features, targets)
    scaler = StandardScalerFromScratch()
    scaled_features = scaler.fit_transform(feature_array)
    model_targets = _targets_for_loss(target_array, configuration.loss_type)
    model = _new_model(configuration, feature_array.shape[1], random_state)
    _fit_model(model, scaled_features, model_targets, configuration)
    return FittedConfiguration(configuration, scaler, model)


def evaluate_fitted_configuration(
    fitted_configuration,
    features,
    targets,
    metric: Metric = accuracy_score,
):
    feature_array, target_array = _validate_dataset(features, targets)
    scaled_features = fitted_configuration.scaler.transform(feature_array)
    model_targets = _targets_for_loss(
        target_array, fitted_configuration.configuration.loss_type
    )
    predictions = fitted_configuration.model.predict(scaled_features)
    return float(metric(model_targets, predictions))


def run_evaluation_protocol(
    split,
    configurations,
    folds=5,
    random_state=42,
    metric: Metric = accuracy_score,
    direction: Direction = "maximize",
):
    """Select on outer train, refit there, then evaluate outer test once."""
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
