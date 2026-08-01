"""Repeated leakage-free evaluation of explicit nonlinear feature mappings."""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Perceptron

from .datasets import generate_moons_dataset
from .evaluation import (
    METRIC_NAMES,
    BenchmarkModelSpec,
    ComponentSeeds,
    DatasetSpec,
    MetricSummary,
    _git_commit_hash,
    _json_default,
    _json_text,
    _learned_parameter_count,
    bootstrap_confidence_interval,
    default_dataset_specs,
    derive_component_seeds,
)
from .feature_mapping import PolynomialFeatures2DFromScratch
from .metrics import BinaryClassificationMetrics, evaluate_binary_classification
from .model_selection import TrainTestSplit, stratified_train_test_split
from .models import (
    ClassicalPerceptronFromScratch,
    LinearHingeClassifierFromScratch,
    LogisticRegressionFromScratch,
)
from .preprocessing import StandardScalerFromScratch


PER_RUN_METRICS_FILENAME = "per_run_metrics.csv"
METRIC_SUMMARY_FILENAME = "metric_summary.csv"
PAIRED_COMPARISONS_FILENAME = "paired_comparisons.csv"
EXPERIMENT_METADATA_FILENAME = "experiment_metadata.json"

FEATURE_MAPPING_PER_RUN_COLUMNS = (
    "experiment_seed",
    "dataset_name",
    "dataset_seed",
    "split_seed",
    "model_seed",
    "dataset_parameters",
    "degree",
    "mapping_name",
    "feature_names",
    "model_name",
    "model_parameters",
    "train_indices",
    "test_indices",
    "train_count",
    "test_count",
    "train_class_0",
    "train_class_1",
    "test_class_0",
    "test_class_1",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "log_loss",
    "confusion_00",
    "confusion_01",
    "confusion_10",
    "confusion_11",
    "fit_duration_seconds",
    "predict_duration_seconds",
    "learned_parameter_count",
    "n_iter",
    "converged",
)

FEATURE_MAPPING_SUMMARY_COLUMNS = (
    "dataset_name",
    "degree",
    "mapping_name",
    "model_name",
    "metric",
    "count",
    "mean",
    "std",
    "median",
    "minimum",
    "maximum",
)

FEATURE_MAPPING_COMPARISON_COLUMNS = (
    "comparison_type",
    "dataset_name",
    "model_name",
    "degree",
    "reference",
    "candidate",
    "metric",
    "count",
    "paired_differences",
    "mean_difference",
    "std_difference",
    "ci_lower",
    "ci_upper",
)


@dataclass(frozen=True)
class FeatureMappingRun:
    """Store feature mapping run values."""
    experiment_seed: int
    dataset_name: str
    dataset_parameters: Mapping[str, object]
    component_seeds: ComponentSeeds
    degree: int
    feature_names: tuple[str, ...]
    model_name: str
    model_parameters: Mapping[str, object]
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    train_class_distribution: tuple[int, int]
    test_class_distribution: tuple[int, int]
    metrics: BinaryClassificationMetrics
    fit_duration: float
    predict_duration: float
    learned_parameter_count: int | None
    n_iter: int | None
    converged: bool | None

    @property
    def mapping_name(self) -> str:
        return "raw" if self.degree == 1 else f"polynomial_degree_{self.degree}"

    def to_row(self) -> dict[str, object]:
        matrix = self.metrics.confusion_matrix
        values = {
            "experiment_seed": self.experiment_seed,
            "dataset_name": self.dataset_name,
            "dataset_seed": self.component_seeds.dataset,
            "split_seed": self.component_seeds.split,
            "model_seed": self.component_seeds.model,
            "dataset_parameters": _json_text(self.dataset_parameters),
            "degree": self.degree,
            "mapping_name": self.mapping_name,
            "feature_names": _json_text(self.feature_names),
            "model_name": self.model_name,
            "model_parameters": _json_text(self.model_parameters),
            "train_indices": _json_text(self.train_indices),
            "test_indices": _json_text(self.test_indices),
            "train_count": len(self.train_indices),
            "test_count": len(self.test_indices),
            "train_class_0": self.train_class_distribution[0],
            "train_class_1": self.train_class_distribution[1],
            "test_class_0": self.test_class_distribution[0],
            "test_class_1": self.test_class_distribution[1],
            "accuracy": self.metrics.accuracy,
            "balanced_accuracy": self.metrics.balanced_accuracy,
            "precision": self.metrics.precision,
            "recall": self.metrics.recall,
            "f1": self.metrics.f1,
            "roc_auc": self.metrics.roc_auc,
            "pr_auc": self.metrics.pr_auc,
            "log_loss": self.metrics.log_loss,
            "confusion_00": matrix[0][0],
            "confusion_01": matrix[0][1],
            "confusion_10": matrix[1][0],
            "confusion_11": matrix[1][1],
            "fit_duration_seconds": self.fit_duration,
            "predict_duration_seconds": self.predict_duration,
            "learned_parameter_count": self.learned_parameter_count,
            "n_iter": self.n_iter,
            "converged": self.converged,
        }
        return {column: values[column] for column in FEATURE_MAPPING_PER_RUN_COLUMNS}


@dataclass(frozen=True)
class FeatureMappingMetricSummary:
    """Store feature mapping metric summary values."""
    dataset_name: str
    degree: int
    mapping_name: str
    model_name: str
    metric: str
    summary: MetricSummary

    def to_row(self) -> dict[str, object]:
        return {
            "dataset_name": self.dataset_name,
            "degree": self.degree,
            "mapping_name": self.mapping_name,
            "model_name": self.model_name,
            "metric": self.metric,
            **asdict(self.summary),
        }


@dataclass(frozen=True)
class FeatureMappingPairedComparison:
    """Store feature mapping paired comparison values."""
    comparison_type: str
    dataset_name: str
    model_name: str | None
    degree: int | None
    reference: str
    candidate: str
    metric: str
    count: int
    paired_differences: tuple[float, ...]
    mean_difference: float
    std_difference: float
    ci_lower: float
    ci_upper: float

    def to_row(self) -> dict[str, object]:
        row = asdict(self)
        row["paired_differences"] = _json_text(self.paired_differences)
        return row


@dataclass(frozen=True)
class FeatureMappingBenchmarkResult:
    """Store feature mapping benchmark result values."""
    experiment_seeds: tuple[int, ...]
    degrees: tuple[int, ...]
    runs: tuple[FeatureMappingRun, ...]
    summaries: tuple[FeatureMappingMetricSummary, ...]
    paired_comparisons: tuple[FeatureMappingPairedComparison, ...]
    dataset_parameters: Mapping[str, Mapping[str, object]]
    model_configurations: Mapping[str, Mapping[str, object]]
    feature_names_by_degree: Mapping[int, tuple[str, ...]]


def default_feature_mapping_dataset_specs() -> tuple[DatasetSpec, ...]:
    """Return default feature mapping dataset specs."""
    return default_dataset_specs() + (
        DatasetSpec(
            name="moons",
            generator=generate_moons_dataset,
            parameters={"number_of_samples": 500, "noise": 0.15},
        ),
    )


def default_feature_mapping_model_specs() -> tuple[BenchmarkModelSpec, ...]:
    """Return default feature mapping model specs."""
    custom_gradient_parameters = {
        "learning_rate": 0.1,
        "epochs": 100,
        "batch_size": 32,
        "l2_strength": 0.0,
        "momentum": 0.0,
        "warm_start": False,
    }
    perceptron_parameters = {
        "learning_rate": 1.0,
        "max_epochs": 100,
        "shuffle": True,
        "warm_start": False,
        "early_stopping": True,
    }
    return (
        BenchmarkModelSpec(
            name="majority_dummy",
            factory=lambda seed: DummyClassifier(strategy="most_frequent"),
            parameters={"strategy": "most_frequent"},
            has_probabilities=True,
        ),
        BenchmarkModelSpec(
            name="custom_perceptron",
            factory=lambda seed: ClassicalPerceptronFromScratch(
                **perceptron_parameters, random_state=seed
            ),
            parameters=perceptron_parameters,
            has_decision_function=True,
        ),
        BenchmarkModelSpec(
            name="custom_logistic",
            factory=lambda seed: LogisticRegressionFromScratch(
                **custom_gradient_parameters, random_state=seed
            ),
            parameters=custom_gradient_parameters,
            has_probabilities=True,
        ),
        BenchmarkModelSpec(
            name="custom_hinge",
            factory=lambda seed: LinearHingeClassifierFromScratch(
                **custom_gradient_parameters, random_state=seed
            ),
            parameters=custom_gradient_parameters,
            has_decision_function=True,
        ),
        BenchmarkModelSpec(
            name="sklearn_logistic",
            factory=lambda seed: LogisticRegression(
                C=1.0,
                solver="lbfgs",
                max_iter=1000,
                random_state=seed,
            ),
            parameters={
                "C": 1.0,
                "solver": "lbfgs",
                "max_iter": 1000,
                "penalty": "l2",
            },
            has_probabilities=True,
        ),
        BenchmarkModelSpec(
            name="sklearn_perceptron",
            factory=lambda seed: Perceptron(
                eta0=1.0,
                max_iter=100,
                tol=1e-3,
                shuffle=True,
                random_state=seed,
            ),
            parameters={
                "eta0": 1.0,
                "max_iter": 100,
                "tol": 0.001,
                "shuffle": True,
                "penalty": None,
            },
            has_decision_function=True,
        ),
    )


def _class_distribution(targets) -> tuple[int, int]:
    array = np.asarray(targets)
    return int(np.count_nonzero(array == 0)), int(np.count_nonzero(array == 1))


def _iteration_state(model, model_name, parameters):
    if model_name == "custom_perceptron":
        return int(model.n_iter_), bool(model.converged_)
    if model_name == "sklearn_perceptron":
        n_iter = int(model.n_iter_)
        # sklearn's tolerance-based stopping is not the same as a zero-error
        # perceptron epoch, so do not report it as classical convergence.
        return n_iter, None
    return None, None


def evaluate_feature_mapping_combinations(
    *,
    split: TrainTestSplit,
    experiment_seed: int,
    dataset_name: str,
    dataset_parameters: Mapping[str, object],
    component_seeds: ComponentSeeds,
    degrees: Sequence[int],
    model_specs: Sequence[BenchmarkModelSpec],
    mapper_factory: Callable[..., object] = PolynomialFeatures2DFromScratch,
    scaler_factory: Callable[[], object] = StandardScalerFromScratch,
) -> tuple[FeatureMappingRun, ...]:
    """Evaluate feature mapping combinations."""
    degrees = tuple(int(degree) for degree in degrees)
    specs = tuple(model_specs)
    if not degrees or len(set(degrees)) != len(degrees):
        raise ValueError("degrees must be a non-empty sequence of unique values")
    if not specs:
        raise ValueError("model_specs must not be empty")

    train_distribution = _class_distribution(split.train_targets)
    test_distribution = _class_distribution(split.test_targets)
    results = []
    for degree in degrees:
        mapper = mapper_factory(degree=degree, include_bias=False)
        mapped_train = mapper.fit_transform(split.train_features)
        mapped_test = mapper.transform(split.test_features)
        feature_names = tuple(str(name) for name in mapper.get_feature_names_out())
        scaler = scaler_factory()
        scaled_train = scaler.fit_transform(mapped_train)
        scaled_test = scaler.transform(mapped_test)

        for spec in specs:
            model = spec.factory(component_seeds.model)
            fit_start = time.perf_counter()
            model.fit(scaled_train, split.train_targets)
            fit_duration = time.perf_counter() - fit_start

            predict_start = time.perf_counter()
            predictions = np.asarray(model.predict(scaled_test))
            scores = None
            probabilities = None
            if spec.has_probabilities:
                probability_matrix = np.asarray(model.predict_proba(scaled_test))
                if probability_matrix.ndim != 2 or probability_matrix.shape[1] != 2:
                    raise ValueError(
                        f"{spec.name}.predict_proba must return two probability columns"
                    )
                probabilities = probability_matrix[:, 1]
                scores = probabilities
            elif spec.has_decision_function:
                scores = np.asarray(model.decision_function(scaled_test))
            predict_duration = time.perf_counter() - predict_start

            metrics = evaluate_binary_classification(
                split.test_targets,
                predictions,
                scores=scores,
                probabilities=probabilities,
            )
            n_iter, converged = _iteration_state(model, spec.name, spec.parameters)
            results.append(
                FeatureMappingRun(
                    experiment_seed=int(experiment_seed),
                    dataset_name=dataset_name,
                    dataset_parameters=dict(dataset_parameters),
                    component_seeds=component_seeds,
                    degree=degree,
                    feature_names=feature_names,
                    model_name=spec.name,
                    model_parameters=dict(spec.parameters),
                    train_indices=tuple(int(value) for value in split.train_indices),
                    test_indices=tuple(int(value) for value in split.test_indices),
                    train_class_distribution=train_distribution,
                    test_class_distribution=test_distribution,
                    metrics=metrics,
                    fit_duration=float(fit_duration),
                    predict_duration=float(predict_duration),
                    learned_parameter_count=_learned_parameter_count(model),
                    n_iter=n_iter,
                    converged=converged,
                )
            )
    return tuple(results)


def aggregate_feature_mapping_metrics(
    runs: Iterable[FeatureMappingRun],
) -> tuple[FeatureMappingMetricSummary, ...]:
    """Aggregate feature mapping metrics."""
    groups: dict[tuple[str, int, str, str], list[float]] = {}
    for run in runs:
        for metric in METRIC_NAMES:
            value = getattr(run.metrics, metric)
            if value is not None:
                groups.setdefault(
                    (run.dataset_name, run.degree, run.model_name, metric), []
                ).append(float(value))
    summaries = []
    for (dataset_name, degree, model_name, metric), values in sorted(groups.items()):
        array = np.asarray(values, dtype=float)
        summaries.append(
            FeatureMappingMetricSummary(
                dataset_name=dataset_name,
                degree=degree,
                mapping_name="raw" if degree == 1 else f"polynomial_degree_{degree}",
                model_name=model_name,
                metric=metric,
                summary=MetricSummary(
                    count=int(array.size),
                    mean=float(np.mean(array)),
                    std=float(np.std(array)),
                    median=float(np.median(array)),
                    minimum=float(np.min(array)),
                    maximum=float(np.max(array)),
                ),
            )
        )
    return tuple(summaries)


def _comparison_from_differences(
    *,
    comparison_type,
    dataset_name,
    model_name,
    degree,
    reference,
    candidate,
    metric,
    differences,
    random_state,
    bootstrap_resamples,
):
    values = np.asarray(differences, dtype=float)
    lower, upper = bootstrap_confidence_interval(
        values,
        random_state=random_state,
        resamples=bootstrap_resamples,
    )
    return FeatureMappingPairedComparison(
        comparison_type=comparison_type,
        dataset_name=dataset_name,
        model_name=model_name,
        degree=degree,
        reference=reference,
        candidate=candidate,
        metric=metric,
        count=int(values.size),
        paired_differences=tuple(float(value) for value in values),
        mean_difference=float(np.mean(values)),
        std_difference=float(np.std(values)),
        ci_lower=lower,
        ci_upper=upper,
    )


def build_feature_mapping_paired_comparisons(
    runs: Iterable[FeatureMappingRun],
    *,
    degree_pairs: Sequence[tuple[int, int]] = ((1, 2), (1, 3), (2, 3)),
    model_pairs: Sequence[tuple[str, str]] = (
        ("sklearn_logistic", "custom_logistic"),
        ("sklearn_perceptron", "custom_perceptron"),
    ),
    metrics: Sequence[str] = ("balanced_accuracy", "roc_auc", "pr_auc"),
    bootstrap_seed: int = 20_240_501,
    bootstrap_resamples: int = 10_000,
) -> tuple[FeatureMappingPairedComparison, ...]:
    """Build feature mapping paired comparisons."""
    indexed = {
        (run.dataset_name, run.experiment_seed, run.degree, run.model_name): run
        for run in runs
    }
    datasets = sorted({key[0] for key in indexed})
    seeds = sorted({key[1] for key in indexed})
    models = sorted({key[3] for key in indexed})
    degrees = sorted({key[2] for key in indexed})
    comparisons = []

    def next_seed():
        return int(
            np.random.SeedSequence(
                [bootstrap_seed, len(comparisons)]
            ).generate_state(1, dtype=np.uint32)[0]
        )

    for dataset_name in datasets:
        for reference_degree, candidate_degree in degree_pairs:
            for model_name in models:
                for metric in metrics:
                    differences = []
                    for experiment_seed in seeds:
                        reference_run = indexed.get(
                            (dataset_name, experiment_seed, reference_degree, model_name)
                        )
                        candidate_run = indexed.get(
                            (dataset_name, experiment_seed, candidate_degree, model_name)
                        )
                        if reference_run is None or candidate_run is None:
                            continue
                        reference_value = getattr(reference_run.metrics, metric)
                        candidate_value = getattr(candidate_run.metrics, metric)
                        if reference_value is not None and candidate_value is not None:
                            differences.append(float(candidate_value - reference_value))
                    if differences:
                        comparisons.append(
                            _comparison_from_differences(
                                comparison_type="degree",
                                dataset_name=dataset_name,
                                model_name=model_name,
                                degree=None,
                                reference=f"degree_{reference_degree}",
                                candidate=f"degree_{candidate_degree}",
                                metric=metric,
                                differences=differences,
                                random_state=next_seed(),
                                bootstrap_resamples=bootstrap_resamples,
                            )
                        )

        for reference_model, candidate_model in model_pairs:
            for degree in degrees:
                for metric in metrics:
                    differences = []
                    for experiment_seed in seeds:
                        reference_run = indexed.get(
                            (dataset_name, experiment_seed, degree, reference_model)
                        )
                        candidate_run = indexed.get(
                            (dataset_name, experiment_seed, degree, candidate_model)
                        )
                        if reference_run is None or candidate_run is None:
                            continue
                        reference_value = getattr(reference_run.metrics, metric)
                        candidate_value = getattr(candidate_run.metrics, metric)
                        if reference_value is not None and candidate_value is not None:
                            differences.append(float(candidate_value - reference_value))
                    if differences:
                        comparisons.append(
                            _comparison_from_differences(
                                comparison_type="model",
                                dataset_name=dataset_name,
                                model_name=None,
                                degree=degree,
                                reference=reference_model,
                                candidate=candidate_model,
                                metric=metric,
                                differences=differences,
                                random_state=next_seed(),
                                bootstrap_resamples=bootstrap_resamples,
                            )
                        )
    return tuple(comparisons)


def run_feature_mapping_benchmark(
    *,
    experiment_seeds: Sequence[int] = tuple(range(20)),
    degrees: Sequence[int] = (1, 2, 3),
    bootstrap_seed: int = 20_240_501,
    bootstrap_resamples: int = 10_000,
    model_specs: Sequence[BenchmarkModelSpec] | None = None,
    dataset_specs: Sequence[DatasetSpec] | None = None,
    test_size: float = 0.3,
) -> FeatureMappingBenchmarkResult:
    """Run feature mapping benchmark."""
    seeds = tuple(int(seed) for seed in experiment_seeds)
    degrees = tuple(int(degree) for degree in degrees)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("experiment_seeds must be non-empty and unique")
    if not degrees or len(set(degrees)) != len(degrees):
        raise ValueError("degrees must be non-empty and unique")
    for degree in degrees:
        PolynomialFeatures2DFromScratch(degree=degree)
    models = tuple(
        default_feature_mapping_model_specs() if model_specs is None else model_specs
    )
    datasets = tuple(
        default_feature_mapping_dataset_specs() if dataset_specs is None else dataset_specs
    )
    runs = []
    for experiment_seed in seeds:
        for dataset_index, dataset in enumerate(datasets):
            component_seeds = derive_component_seeds(experiment_seed, dataset_index)
            features, targets = dataset.generator(
                **dict(dataset.parameters), random_state=component_seeds.dataset
            )
            split = stratified_train_test_split(
                features,
                targets,
                test_size=test_size,
                random_state=component_seeds.split,
            )
            runs.extend(
                evaluate_feature_mapping_combinations(
                    split=split,
                    experiment_seed=experiment_seed,
                    dataset_name=dataset.name,
                    dataset_parameters=dataset.parameters,
                    component_seeds=component_seeds,
                    degrees=degrees,
                    model_specs=models,
                )
            )
    ordered_runs = tuple(
        sorted(
            runs,
            key=lambda run: (
                run.dataset_name,
                run.experiment_seed,
                run.degree,
                run.model_name,
            ),
        )
    )
    summaries = aggregate_feature_mapping_metrics(ordered_runs)
    available_models = {spec.name for spec in models}
    model_pairs = tuple(
        pair
        for pair in (
            ("sklearn_logistic", "custom_logistic"),
            ("sklearn_perceptron", "custom_perceptron"),
        )
        if pair[0] in available_models and pair[1] in available_models
    )
    paired = build_feature_mapping_paired_comparisons(
        ordered_runs,
        degree_pairs=tuple(
            pair
            for pair in ((1, 2), (1, 3), (2, 3))
            if pair[0] in degrees and pair[1] in degrees
        ),
        model_pairs=model_pairs,
        bootstrap_seed=bootstrap_seed,
        bootstrap_resamples=bootstrap_resamples,
    )
    feature_names_by_degree = {}
    sample = np.zeros((1, 2))
    for degree in degrees:
        mapper = PolynomialFeatures2DFromScratch(degree).fit(sample)
        feature_names_by_degree[degree] = tuple(mapper.get_feature_names_out())
    return FeatureMappingBenchmarkResult(
        experiment_seeds=seeds,
        degrees=degrees,
        runs=ordered_runs,
        summaries=summaries,
        paired_comparisons=paired,
        dataset_parameters={dataset.name: dict(dataset.parameters) for dataset in datasets},
        model_configurations={model.name: dict(model.parameters) for model in models},
        feature_names_by_degree=feature_names_by_degree,
    )


def build_feature_mapping_metadata(
    benchmark: FeatureMappingBenchmarkResult,
    *,
    bootstrap_seed: int,
    bootstrap_resamples: int,
) -> dict[str, object]:
    """Build feature mapping metadata."""
    return {
        "commit_hash": _git_commit_hash(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
        "command_python": Path(sys.executable).name,
        "seed_count": len(benchmark.experiment_seeds),
        "experiment_seeds": list(benchmark.experiment_seeds),
        "degrees": list(benchmark.degrees),
        "feature_names_by_degree": benchmark.feature_names_by_degree,
        "dataset_parameters": benchmark.dataset_parameters,
        "model_configurations": benchmark.model_configurations,
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_resamples": bootstrap_resamples,
    }


def _write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _representative_boundary_data(degree):
    datasets = default_feature_mapping_dataset_specs()
    dataset_index = next(i for i, dataset in enumerate(datasets) if dataset.name == "circle")
    dataset = datasets[dataset_index]
    component_seeds = derive_component_seeds(0, dataset_index)
    features, targets = dataset.generator(
        **dict(dataset.parameters), random_state=component_seeds.dataset
    )
    split = stratified_train_test_split(
        features, targets, test_size=0.3, random_state=component_seeds.split
    )
    mapper = PolynomialFeatures2DFromScratch(degree).fit(split.train_features)
    scaler = StandardScalerFromScratch().fit(mapper.transform(split.train_features))
    spec = next(
        spec
        for spec in default_feature_mapping_model_specs()
        if spec.name == "custom_logistic"
    )
    model = spec.factory(component_seeds.model)
    model.fit(
        scaler.transform(mapper.transform(split.train_features)), split.train_targets
    )
    return split, mapper, scaler, model


def _save_decision_boundary(degree, path, show):
    import matplotlib.pyplot as plt

    split, mapper, scaler, model = _representative_boundary_data(degree)
    all_features = np.vstack((split.train_features, split.test_features))
    lower = np.min(all_features, axis=0) - 0.15
    upper = np.max(all_features, axis=0) + 0.15
    first, second = np.meshgrid(
        np.linspace(lower[0], upper[0], 250),
        np.linspace(lower[1], upper[1], 250),
    )
    grid = np.column_stack((first.ravel(), second.ravel()))
    grid_predictions = model.predict(scaler.transform(mapper.transform(grid)))
    figure, axis = plt.subplots(figsize=(8, 7))
    axis.contourf(first, second, grid_predictions.reshape(first.shape), alpha=0.25)
    points = axis.scatter(
        split.test_features[:, 0],
        split.test_features[:, 1],
        c=split.test_targets,
        edgecolors="black",
    )
    axis.set_title(
        f"Circle — custom logistic — {'raw features' if degree == 1 else f'degree {degree}'}"
    )
    axis.set_xlabel("x1")
    axis.set_ylabel("x2")
    axis.legend(*points.legend_elements(), title="Class")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(figure)


def _save_balanced_accuracy_plot(benchmark, path, show):
    import matplotlib.pyplot as plt

    values = []
    labels = []
    for dataset_name in sorted({run.dataset_name for run in benchmark.runs}):
        for degree in benchmark.degrees:
            group = [
                run.metrics.balanced_accuracy
                for run in benchmark.runs
                if run.dataset_name == dataset_name
                and run.degree == degree
                and run.model_name == "custom_logistic"
            ]
            if group:
                values.append(group)
                labels.append(f"{dataset_name}\ndegree {degree}")
    figure, axis = plt.subplots(figsize=(14, 7))
    axis.boxplot(values, tick_labels=labels)
    axis.set_title("Custom logistic balanced accuracy by feature degree")
    axis.set_xlabel("Dataset and polynomial degree")
    axis.set_ylabel("Balanced accuracy")
    axis.tick_params(axis="x", labelrotation=45)
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(figure)


def _save_paired_improvement_plot(benchmark, path, show):
    import matplotlib.pyplot as plt

    groups = []
    labels = []
    for comparison in benchmark.paired_comparisons:
        if (
            comparison.comparison_type == "degree"
            and comparison.reference == "degree_1"
            and comparison.candidate == "degree_2"
            and comparison.metric == "balanced_accuracy"
        ):
            groups.append(comparison.paired_differences)
            labels.append(f"{comparison.dataset_name}\n{comparison.model_name}")
    figure, axis = plt.subplots(figsize=(16, 7))
    axis.boxplot(groups, tick_labels=labels)
    axis.axhline(0.0)
    axis.set_title("Paired balanced-accuracy improvement: degree 2 minus raw")
    axis.set_xlabel("Dataset and model")
    axis.set_ylabel("Paired balanced-accuracy difference")
    axis.tick_params(axis="x", labelrotation=55)
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(figure)


def _save_feature_mapping_plots(benchmark, figures_directory, show):
    filenames = {
        1: "decision_boundaries_raw.png",
        2: "decision_boundaries_degree_2.png",
        3: "decision_boundaries_degree_3.png",
    }
    for degree, filename in filenames.items():
        if degree in benchmark.degrees:
            _save_decision_boundary(degree, figures_directory / filename, show)
    _save_balanced_accuracy_plot(
        benchmark, figures_directory / "balanced_accuracy_by_degree.png", show
    )
    if 1 in benchmark.degrees and 2 in benchmark.degrees:
        _save_paired_improvement_plot(
            benchmark,
            figures_directory / "paired_improvement_degree_2_vs_raw.png",
            show,
        )


def save_feature_mapping_results(
    benchmark: FeatureMappingBenchmarkResult,
    metadata: Mapping[str, object],
    output_directory: str | Path,
    *,
    create_plots: bool = True,
    show: bool = False,
) -> None:
    """Save feature mapping results."""
    output_path = Path(output_directory)
    tables_directory = output_path / "tables"
    figures_directory = output_path / "figures"
    tables_directory.mkdir(parents=True, exist_ok=True)
    if create_plots:
        figures_directory.mkdir(parents=True, exist_ok=True)
    _write_csv(
        tables_directory / PER_RUN_METRICS_FILENAME,
        FEATURE_MAPPING_PER_RUN_COLUMNS,
        (run.to_row() for run in benchmark.runs),
    )
    _write_csv(
        tables_directory / METRIC_SUMMARY_FILENAME,
        FEATURE_MAPPING_SUMMARY_COLUMNS,
        (summary.to_row() for summary in benchmark.summaries),
    )
    _write_csv(
        tables_directory / PAIRED_COMPARISONS_FILENAME,
        FEATURE_MAPPING_COMPARISON_COLUMNS,
        (comparison.to_row() for comparison in benchmark.paired_comparisons),
    )
    with (tables_directory / EXPERIMENT_METADATA_FILENAME).open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(
            metadata,
            handle,
            default=_json_default,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")
    if create_plots:
        _save_feature_mapping_plots(benchmark, figures_directory, show)
