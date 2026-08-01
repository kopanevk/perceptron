"""Leakage-free repeated evaluation for binary linear classifiers.

The benchmark in this module uses fixed model configurations.  Every model in
one run receives the same outer-train and outer-test observations after one
scaler has been fitted exclusively on the outer-train partition.
"""

from __future__ import annotations

import csv
import json
import platform
import subprocess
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
from sklearn.svm import LinearSVC

from .datasets import (
    generate_circle_data,
    generate_gaussian_data,
    generate_xor_data,
)
from .metrics import BinaryClassificationMetrics, evaluate_binary_classification
from .model_selection import TrainTestSplit, stratified_train_test_split
from .models import LinearHingeClassifierFromScratch, LogisticRegressionFromScratch
from .preprocessing import StandardScalerFromScratch


PER_RUN_METRICS_FILENAME = "per_run_metrics.csv"
METRIC_SUMMARY_FILENAME = "metric_summary.csv"
PAIRED_COMPARISONS_FILENAME = "paired_comparisons.csv"
BENCHMARK_METADATA_FILENAME = "benchmark_metadata.json"

METRIC_NAMES = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "log_loss",
)

PER_RUN_COLUMNS = (
    "experiment_seed",
    "dataset_name",
    "dataset_seed",
    "split_seed",
    "model_seed",
    "dataset_parameters",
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
)

METRIC_SUMMARY_COLUMNS = (
    "dataset_name",
    "model_name",
    "metric",
    "count",
    "mean",
    "std",
    "median",
    "minimum",
    "maximum",
)

PAIRED_COMPARISON_COLUMNS = (
    "dataset_name",
    "reference_model",
    "candidate_model",
    "metric",
    "count",
    "paired_differences",
    "mean_difference",
    "std_difference",
    "ci_lower",
    "ci_upper",
)


@dataclass(frozen=True)
class ComponentSeeds:
    """Store component seeds values."""
    dataset: int
    split: int
    model: int


@dataclass(frozen=True)
class BenchmarkModelSpec:
    """Store benchmark model spec values."""
    name: str
    factory: Callable[[int], object]
    parameters: Mapping[str, object]
    has_probabilities: bool = False
    has_decision_function: bool = False


@dataclass(frozen=True)
class DatasetSpec:
    """Store dataset spec values."""
    name: str
    generator: Callable[..., tuple[np.ndarray, np.ndarray]]
    parameters: Mapping[str, object]


@dataclass(frozen=True)
class EvaluationRun:
    """Store evaluation run values."""
    experiment_seed: int
    dataset_name: str
    dataset_parameters: Mapping[str, object]
    component_seeds: ComponentSeeds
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

    def to_row(self) -> dict[str, object]:
        matrix = self.metrics.confusion_matrix
        values = {
            "experiment_seed": self.experiment_seed,
            "dataset_name": self.dataset_name,
            "dataset_seed": self.component_seeds.dataset,
            "split_seed": self.component_seeds.split,
            "model_seed": self.component_seeds.model,
            "dataset_parameters": _json_text(self.dataset_parameters),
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
        }
        return {column: values[column] for column in PER_RUN_COLUMNS}


@dataclass(frozen=True)
class MetricSummary:
    """Store metric summary values."""
    count: int
    mean: float
    std: float
    median: float
    minimum: float
    maximum: float


@dataclass(frozen=True)
class AggregatedMetric:
    """Store aggregated metric values."""
    dataset_name: str
    model_name: str
    metric: str
    summary: MetricSummary

    def to_row(self) -> dict[str, object]:
        return {
            "dataset_name": self.dataset_name,
            "model_name": self.model_name,
            "metric": self.metric,
            **asdict(self.summary),
        }


@dataclass(frozen=True)
class PairedComparison:
    """Store paired comparison values."""
    dataset_name: str
    reference_model: str
    candidate_model: str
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
class RepeatedEvaluationResult:
    """Store repeated evaluation result values."""
    experiment_seeds: tuple[int, ...]
    runs: tuple[EvaluationRun, ...]
    summaries: tuple[AggregatedMetric, ...]
    paired_comparisons: tuple[PairedComparison, ...]
    dataset_parameters: Mapping[str, Mapping[str, object]]
    model_configurations: Mapping[str, Mapping[str, object]]


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _json_text(value) -> str:
    return json.dumps(
        value,
        default=_json_default,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def derive_component_seeds(experiment_seed: int, dataset_index: int) -> ComponentSeeds:
    """Derive independent deterministic component seeds without global RNG state."""
    if isinstance(experiment_seed, (bool, np.bool_)) or not isinstance(
        experiment_seed, (int, np.integer)
    ):
        raise TypeError("experiment_seed must be an integer")
    if isinstance(dataset_index, (bool, np.bool_)) or not isinstance(
        dataset_index, (int, np.integer)
    ):
        raise TypeError("dataset_index must be an integer")
    if dataset_index < 0:
        raise ValueError("dataset_index must be non-negative")
    children = np.random.SeedSequence(
        [int(experiment_seed), int(dataset_index)]
    ).spawn(3)
    values = [int(child.generate_state(1, dtype=np.uint32)[0]) for child in children]
    return ComponentSeeds(*values)


def default_dataset_specs() -> tuple[DatasetSpec, ...]:
    """Return default dataset specs."""
    return (
        DatasetSpec(
            name="gaussian_blobs",
            generator=generate_gaussian_data,
            parameters={
                "n_samples": 500,
                "center_0": [-2.0, -2.0],
                "center_1": [2.0, 2.0],
                "covariance": [[1.0, 0.0], [0.0, 1.0]],
                "noise": 0.0,
            },
        ),
        DatasetSpec(
            name="xor",
            generator=generate_xor_data,
            parameters={"n_samples": 500, "noise": 0.0},
        ),
        DatasetSpec(
            name="circle",
            generator=generate_circle_data,
            parameters={"n_samples": 500, "radius": 0.5, "noise": 0.0},
        ),
    )


def default_model_specs() -> tuple[BenchmarkModelSpec, ...]:
    """Return default model specs."""
    custom_parameters = {
        "learning_rate": 0.1,
        "epochs": 100,
        "batch_size": 32,
        "l2_strength": 0.0,
        "momentum": 0.0,
        "warm_start": False,
    }
    return (
        BenchmarkModelSpec(
            name="majority_dummy",
            factory=lambda seed: DummyClassifier(strategy="most_frequent"),
            parameters={"strategy": "most_frequent"},
            has_probabilities=True,
        ),
        BenchmarkModelSpec(
            name="custom_logistic",
            factory=lambda seed: LogisticRegressionFromScratch(
                **custom_parameters, random_state=seed
            ),
            parameters=custom_parameters,
            has_probabilities=True,
        ),
        BenchmarkModelSpec(
            name="sklearn_logistic",
            factory=lambda seed: LogisticRegression(
                C=1.0, solver="lbfgs", max_iter=1000, random_state=seed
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
            name="custom_hinge",
            factory=lambda seed: LinearHingeClassifierFromScratch(
                **custom_parameters, random_state=seed
            ),
            parameters=custom_parameters,
            has_decision_function=True,
        ),
        BenchmarkModelSpec(
            name="linear_svc",
            factory=lambda seed: LinearSVC(
                C=1.0, loss="squared_hinge", max_iter=10_000, random_state=seed
            ),
            parameters={
                "C": 1.0,
                "loss": "squared_hinge",
                "max_iter": 10_000,
            },
            has_decision_function=True,
        ),
        BenchmarkModelSpec(
            name="sklearn_perceptron",
            factory=lambda seed: Perceptron(
                max_iter=1000,
                tol=1e-3,
                shuffle=True,
                random_state=seed,
            ),
            parameters={
                "max_iter": 1000,
                "tol": 0.001,
                "shuffle": True,
                "penalty": None,
            },
            has_decision_function=True,
        ),
    )


def _class_distribution(targets: np.ndarray) -> tuple[int, int]:
    return (
        int(np.count_nonzero(targets == 0)),
        int(np.count_nonzero(targets == 1)),
    )


def _learned_parameter_count(model: object) -> int | None:
    if hasattr(model, "weights_") and hasattr(model, "bias_"):
        return int(np.asarray(model.weights_).size + 1)
    if hasattr(model, "coef_") and hasattr(model, "intercept_"):
        return int(np.asarray(model.coef_).size + np.asarray(model.intercept_).size)
    if isinstance(model, DummyClassifier):
        return 0
    return None


def evaluate_models_on_split(
    *,
    split: TrainTestSplit,
    experiment_seed: int,
    dataset_name: str,
    dataset_parameters: Mapping[str, object],
    component_seeds: ComponentSeeds,
    model_specs: Sequence[BenchmarkModelSpec],
    scaler_factory: Callable[[], object] = StandardScalerFromScratch,
) -> tuple[EvaluationRun, ...]:
    """Fit all fixed models on the same scaled outer split."""
    specs = tuple(model_specs)
    if not specs:
        raise ValueError("model_specs must not be empty")

    scaler = scaler_factory()
    scaled_train = scaler.fit_transform(split.train_features)
    scaled_test = scaler.transform(split.test_features)
    train_distribution = _class_distribution(split.train_targets)
    test_distribution = _class_distribution(split.test_targets)
    results = []

    for spec in specs:
        model = spec.factory(component_seeds.model)
        fit_start = time.perf_counter()
        model.fit(scaled_train, split.train_targets)
        fit_duration = time.perf_counter() - fit_start

        predict_start = time.perf_counter()
        predictions = np.asarray(model.predict(scaled_test))
        probabilities = None
        scores = None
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
        results.append(
            EvaluationRun(
                experiment_seed=int(experiment_seed),
                dataset_name=dataset_name,
                dataset_parameters=dict(dataset_parameters),
                component_seeds=component_seeds,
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
            )
        )
    return tuple(results)


def aggregate_metric_summaries(
    runs: Iterable[EvaluationRun],
) -> tuple[AggregatedMetric, ...]:
    """Aggregate metric summaries."""
    groups: dict[tuple[str, str, str], list[float]] = {}
    for run in runs:
        for metric in METRIC_NAMES:
            value = getattr(run.metrics, metric)
            if value is not None:
                groups.setdefault(
                    (run.dataset_name, run.model_name, metric), []
                ).append(float(value))

    summaries = []
    for (dataset_name, model_name, metric), values in sorted(groups.items()):
        array = np.asarray(values, dtype=float)
        summaries.append(
            AggregatedMetric(
                dataset_name=dataset_name,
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


def bootstrap_confidence_interval(
    paired_differences: Sequence[float] | np.ndarray,
    *,
    random_state: int,
    resamples: int = 10_000,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    """Compute confidence interval."""
    differences = np.asarray(paired_differences, dtype=float)
    if differences.ndim != 1 or differences.size == 0:
        raise ValueError("paired_differences must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(differences)):
        raise ValueError("paired_differences must contain only finite values")
    if isinstance(resamples, bool) or not isinstance(resamples, (int, np.integer)):
        raise TypeError("resamples must be an integer")
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1")

    rng = np.random.default_rng(random_state)
    indices = rng.integers(
        0, differences.size, size=(int(resamples), differences.size)
    )
    bootstrap_means = np.mean(differences[indices], axis=1)
    tail = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(bootstrap_means, [tail, 1.0 - tail])
    return float(lower), float(upper)


DEFAULT_COMPARISON_PAIRS = (
    ("sklearn_logistic", "custom_logistic"),
    ("linear_svc", "custom_hinge"),
    ("sklearn_perceptron", "custom_hinge"),
    ("majority_dummy", "custom_logistic"),
    ("majority_dummy", "custom_hinge"),
)


def build_paired_comparisons(
    runs: Iterable[EvaluationRun],
    *,
    pairs: Sequence[tuple[str, str]] = DEFAULT_COMPARISON_PAIRS,
    metrics: Sequence[str] = ("accuracy", "balanced_accuracy", "f1", "roc_auc", "pr_auc"),
    bootstrap_seed: int = 20_240_401,
    bootstrap_resamples: int = 10_000,
) -> tuple[PairedComparison, ...]:
    """Build paired comparisons."""
    indexed = {
        (run.dataset_name, run.experiment_seed, run.model_name): run
        for run in runs
    }
    datasets = sorted({key[0] for key in indexed})
    seeds = sorted({key[1] for key in indexed})
    comparisons = []

    for dataset_name in datasets:
        for reference_model, candidate_model in pairs:
            for metric_index, metric in enumerate(metrics):
                if metric not in METRIC_NAMES:
                    raise ValueError(f"unsupported metric: {metric}")
                differences = []
                for experiment_seed in seeds:
                    reference = indexed.get(
                        (dataset_name, experiment_seed, reference_model)
                    )
                    candidate = indexed.get(
                        (dataset_name, experiment_seed, candidate_model)
                    )
                    if reference is None or candidate is None:
                        continue
                    reference_value = getattr(reference.metrics, metric)
                    candidate_value = getattr(candidate.metrics, metric)
                    if reference_value is None or candidate_value is None:
                        continue
                    differences.append(float(candidate_value - reference_value))
                if not differences:
                    continue
                difference_array = np.asarray(differences, dtype=float)
                pair_seed = int(
                    np.random.SeedSequence(
                        [bootstrap_seed, len(comparisons), metric_index]
                    ).generate_state(1, dtype=np.uint32)[0]
                )
                lower, upper = bootstrap_confidence_interval(
                    difference_array,
                    random_state=pair_seed,
                    resamples=bootstrap_resamples,
                )
                comparisons.append(
                    PairedComparison(
                        dataset_name=dataset_name,
                        reference_model=reference_model,
                        candidate_model=candidate_model,
                        metric=metric,
                        count=int(difference_array.size),
                        paired_differences=tuple(float(x) for x in difference_array),
                        mean_difference=float(np.mean(difference_array)),
                        std_difference=float(np.std(difference_array)),
                        ci_lower=lower,
                        ci_upper=upper,
                    )
                )
    return tuple(comparisons)


def run_repeated_benchmark(
    *,
    experiment_seeds: Sequence[int] = tuple(range(20)),
    bootstrap_seed: int = 20_240_401,
    bootstrap_resamples: int = 10_000,
    model_specs: Sequence[BenchmarkModelSpec] | None = None,
    dataset_specs: Sequence[DatasetSpec] | None = None,
    test_size: float = 0.3,
) -> RepeatedEvaluationResult:
    """Run repeated benchmark."""
    seeds = tuple(int(seed) for seed in experiment_seeds)
    if not seeds:
        raise ValueError("experiment_seeds must not be empty")
    if len(set(seeds)) != len(seeds):
        raise ValueError("experiment_seeds must be unique")
    models = tuple(default_model_specs() if model_specs is None else model_specs)
    datasets = tuple(default_dataset_specs() if dataset_specs is None else dataset_specs)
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
                evaluate_models_on_split(
                    split=split,
                    experiment_seed=experiment_seed,
                    dataset_name=dataset.name,
                    dataset_parameters=dataset.parameters,
                    component_seeds=component_seeds,
                    model_specs=models,
                )
            )

    ordered_runs = tuple(
        sorted(runs, key=lambda run: (run.dataset_name, run.experiment_seed, run.model_name))
    )
    summaries = aggregate_metric_summaries(ordered_runs)
    available_names = {spec.name for spec in models}
    pairs = tuple(
        pair
        for pair in DEFAULT_COMPARISON_PAIRS
        if pair[0] in available_names and pair[1] in available_names
    )
    if not pairs and len(models) >= 2:
        pairs = ((models[1].name, models[0].name),)
    paired = build_paired_comparisons(
        ordered_runs,
        pairs=pairs,
        bootstrap_seed=bootstrap_seed,
        bootstrap_resamples=bootstrap_resamples,
    )
    return RepeatedEvaluationResult(
        experiment_seeds=seeds,
        runs=ordered_runs,
        summaries=summaries,
        paired_comparisons=paired,
        dataset_parameters={spec.name: dict(spec.parameters) for spec in datasets},
        model_configurations={spec.name: dict(spec.parameters) for spec in models},
    )


def _git_commit_hash() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    value = completed.stdout.strip()
    return value or None


def build_benchmark_metadata(
    benchmark: RepeatedEvaluationResult,
    *,
    bootstrap_seed: int,
    bootstrap_resamples: int,
) -> dict[str, object]:
    """Build benchmark metadata."""
    return {
        "commit_hash": _git_commit_hash(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
        "seed_count": len(benchmark.experiment_seeds),
        "experiment_seeds": list(benchmark.experiment_seeds),
        "dataset_parameters": benchmark.dataset_parameters,
        "model_configurations": benchmark.model_configurations,
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_resamples": bootstrap_resamples,
        "command_python": Path(sys.executable).name,
    }


def _write_csv(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _save_metric_plots(
    benchmark: RepeatedEvaluationResult,
    figures_directory: Path,
    *,
    show: bool,
) -> None:
    import matplotlib.pyplot as plt

    model_order = [
        "majority_dummy",
        "custom_logistic",
        "sklearn_logistic",
        "custom_hinge",
        "linear_svc",
        "sklearn_perceptron",
    ]
    dataset_order = ["gaussian_blobs", "xor", "circle"]
    plot_specs = (
        ("accuracy", "Accuracy by model", "Accuracy", "accuracy_by_model.png"),
        (
            "balanced_accuracy",
            "Balanced accuracy by model",
            "Balanced accuracy",
            "balanced_accuracy_by_model.png",
        ),
        ("roc_auc", "ROC-AUC by model", "ROC-AUC", "roc_auc_by_model.png"),
        ("pr_auc", "PR-AUC by model", "Average precision", "pr_auc_by_model.png"),
    )
    for metric, title, ylabel, filename in plot_specs:
        values = []
        labels = []
        for dataset_name in dataset_order:
            for model_name in model_order:
                group = [
                    getattr(run.metrics, metric)
                    for run in benchmark.runs
                    if run.dataset_name == dataset_name and run.model_name == model_name
                ]
                available = [float(value) for value in group if value is not None]
                if available:
                    values.append(available)
                    labels.append(f"{dataset_name}\n{model_name}")
        figure, axis = plt.subplots(figsize=(18, 7))
        axis.boxplot(values, tick_labels=labels)
        axis.set_title(title)
        axis.set_xlabel("Dataset and model")
        axis.set_ylabel(ylabel)
        axis.tick_params(axis="x", labelrotation=55)
        axis.grid(axis="y", alpha=0.3)
        figure.tight_layout()
        figure.savefig(figures_directory / filename, dpi=150)
        if show:
            plt.show()
        plt.close(figure)


def save_benchmark_results(
    benchmark: RepeatedEvaluationResult,
    metadata: Mapping[str, object],
    output_directory: str | Path,
    *,
    create_plots: bool = True,
    show: bool = False,
) -> None:
    """Save benchmark results."""
    output_path = Path(output_directory)
    tables_directory = output_path / "tables"
    figures_directory = output_path / "figures"
    tables_directory.mkdir(parents=True, exist_ok=True)
    if create_plots:
        figures_directory.mkdir(parents=True, exist_ok=True)

    _write_csv(
        tables_directory / PER_RUN_METRICS_FILENAME,
        PER_RUN_COLUMNS,
        (run.to_row() for run in benchmark.runs),
    )
    _write_csv(
        tables_directory / METRIC_SUMMARY_FILENAME,
        METRIC_SUMMARY_COLUMNS,
        (summary.to_row() for summary in benchmark.summaries),
    )
    _write_csv(
        tables_directory / PAIRED_COMPARISONS_FILENAME,
        PAIRED_COMPARISON_COLUMNS,
        (comparison.to_row() for comparison in benchmark.paired_comparisons),
    )
    with (tables_directory / BENCHMARK_METADATA_FILENAME).open(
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
        _save_metric_plots(benchmark, figures_directory, show=show)
