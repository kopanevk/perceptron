"""Paired evaluation of manual features and a learned NumPy representation."""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier

from .evaluation import (
    BENCHMARK_METADATA_FILENAME,
    METRIC_NAMES,
    METRIC_SUMMARY_COLUMNS,
    PAIRED_COMPARISON_COLUMNS,
    AggregatedMetric,
    BenchmarkModelSpec,
    ComponentSeeds,
    DatasetSpec,
    PairedComparison,
    _git_commit_hash,
    _json_default,
    _json_text,
    _learned_parameter_count,
    _write_csv,
    aggregate_metric_summaries,
    build_paired_comparisons,
    derive_component_seeds,
)
from .feature_mapping import PolynomialFeatures2DFromScratch
from .feature_mapping_evaluation import default_feature_mapping_dataset_specs
from .metrics import BinaryClassificationMetrics, evaluate_binary_classification
from .model_selection import TrainTestSplit, stratified_train_test_split
from .models import LogisticRegressionFromScratch, MLPBinaryClassifierFromScratch
from .preprocessing import StandardScalerFromScratch


PER_RUN_METRICS_FILENAME = "per_run_metrics.csv"
METRIC_SUMMARY_FILENAME = "metric_summary.csv"
PAIRED_COMPARISONS_FILENAME = "paired_comparisons.csv"
EXPERIMENT_METADATA_FILENAME = "experiment_metadata.json"

PER_RUN_COLUMNS = (
    "experiment_seed",
    "dataset_name",
    "dataset_seed",
    "split_seed",
    "model_seed",
    "dataset_parameters",
    "model_name",
    "model_parameters",
    "preprocessing_name",
    "feature_degree",
    "feature_names",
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
    "final_train_loss",
    "final_validation_loss",
)

GEOMETRY_DEGREES = {
    "gaussian_blobs": 1,
    "xor": 2,
    "circle": 2,
    "moons": 3,
}

DEFAULT_BOOTSTRAP_SEED = 20_240_601


@dataclass(frozen=True)
class RepresentationRun:
    """Store representation run values."""
    experiment_seed: int
    dataset_name: str
    dataset_parameters: Mapping[str, object]
    component_seeds: ComponentSeeds
    model_name: str
    model_parameters: Mapping[str, object]
    preprocessing_name: str
    feature_degree: int
    feature_names: tuple[str, ...]
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    train_class_distribution: tuple[int, int]
    test_class_distribution: tuple[int, int]
    metrics: BinaryClassificationMetrics
    fit_duration: float
    predict_duration: float
    learned_parameter_count: int | None
    final_train_loss: float | None
    final_validation_loss: float | None

    def to_row(self):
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
            "preprocessing_name": self.preprocessing_name,
            "feature_degree": self.feature_degree,
            "feature_names": _json_text(self.feature_names),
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
            "final_train_loss": self.final_train_loss,
            "final_validation_loss": self.final_validation_loss,
        }
        return {column: values[column] for column in PER_RUN_COLUMNS}


@dataclass(frozen=True)
class RepresentationBenchmarkResult:
    """Store representation benchmark result values."""
    experiment_seeds: tuple[int, ...]
    runs: tuple[RepresentationRun, ...]
    summaries: tuple[AggregatedMetric, ...]
    paired_comparisons: tuple[PairedComparison, ...]
    dataset_parameters: Mapping[str, Mapping[str, object]]
    model_configurations: Mapping[str, Mapping[str, object]]
    mlp_configuration: Mapping[str, object]


def fixed_mlp_configuration(**overrides):
    """Return fixed mlp configuration."""
    configuration = {
        "hidden_units": 16,
        "activation": "tanh",
        "learning_rate": 0.05,
        "max_epochs": 2000,
        "batch_size": 32,
        "l2_strength": 1e-4,
        "shuffle": True,
        "warm_start": False,
    }
    configuration.update(overrides)
    return configuration


def default_representation_model_specs(mlp_configuration=None):
    """Return default representation model specs."""
    logistic_parameters = {
        "learning_rate": 0.1,
        "epochs": 100,
        "batch_size": 32,
        "l2_strength": 0.0,
        "momentum": 0.0,
        "warm_start": False,
    }
    mlp_parameters = fixed_mlp_configuration(
        **({} if mlp_configuration is None else dict(mlp_configuration))
    )
    logistic_spec = lambda name: BenchmarkModelSpec(
        name=name,
        factory=lambda seed: LogisticRegressionFromScratch(
            **logistic_parameters, random_state=seed
        ),
        parameters=logistic_parameters,
        has_probabilities=True,
    )
    return (
        BenchmarkModelSpec(
            name="majority_dummy",
            factory=lambda seed: DummyClassifier(strategy="most_frequent"),
            parameters={"strategy": "most_frequent"},
            has_probabilities=True,
        ),
        logistic_spec("raw_logistic"),
        logistic_spec("polynomial_degree_2_logistic"),
        logistic_spec("polynomial_degree_3_logistic"),
        logistic_spec("geometry_informed_logistic"),
        BenchmarkModelSpec(
            name="raw_numpy_mlp",
            factory=lambda seed: MLPBinaryClassifierFromScratch(
                **mlp_parameters, random_state=seed
            ),
            parameters=mlp_parameters,
            has_probabilities=True,
        ),
    )


def _model_degree(model_name, dataset_name):
    if model_name == "polynomial_degree_2_logistic":
        return 2
    if model_name == "polynomial_degree_3_logistic":
        return 3
    if model_name == "geometry_informed_logistic":
        return GEOMETRY_DEGREES[dataset_name]
    return 1


def _preprocessing_name(model_name, degree):
    if model_name == "raw_numpy_mlp":
        return "raw_scaled_for_mlp"
    if degree == 1:
        return "raw_scaled"
    return f"polynomial_degree_{degree}_scaled"


def _class_distribution(targets):
    targets = np.asarray(targets)
    return int(np.count_nonzero(targets == 0)), int(np.count_nonzero(targets == 1))


def _loss_tail(model, key):
    history = getattr(model, "history_", None)
    if not history or not history.get(key):
        return None
    return float(history[key][-1])


def _parameter_count(model):
    if hasattr(model, "number_of_parameters_"):
        return int(model.number_of_parameters_)
    return _learned_parameter_count(model)


def _prepare_feature_spaces(
    split,
    *,
    mapper_factory=PolynomialFeatures2DFromScratch,
    scaler_factory=StandardScalerFromScratch,
):
    raw_scaler = scaler_factory()
    spaces = {
        1: (
            raw_scaler.fit_transform(split.train_features),
            raw_scaler.transform(split.test_features),
            ("x1", "x2"),
            None,
            raw_scaler,
        )
    }
    for degree in (2, 3):
        mapper = mapper_factory(degree=degree, include_bias=False)
        mapped_train = mapper.fit_transform(split.train_features)
        mapped_test = mapper.transform(split.test_features)
        scaler = scaler_factory()
        spaces[degree] = (
            scaler.fit_transform(mapped_train),
            scaler.transform(mapped_test),
            tuple(str(name) for name in mapper.get_feature_names_out()),
            mapper,
            scaler,
        )
    return spaces


def evaluate_representations_on_split(
    *,
    split: TrainTestSplit,
    experiment_seed: int,
    dataset_name: str,
    dataset_parameters: Mapping[str, object],
    component_seeds: ComponentSeeds,
    model_specs: Sequence[BenchmarkModelSpec],
    mapper_factory: Callable[..., object] = PolynomialFeatures2DFromScratch,
    scaler_factory: Callable[[], object] = StandardScalerFromScratch,
):
    """Evaluate representations on split."""
    specs = tuple(model_specs)
    expected_names = {
        "majority_dummy",
        "raw_logistic",
        "polynomial_degree_2_logistic",
        "polynomial_degree_3_logistic",
        "geometry_informed_logistic",
        "raw_numpy_mlp",
    }
    if {spec.name for spec in specs} != expected_names:
        raise ValueError("model_specs must contain the six representation models")
    spaces = _prepare_feature_spaces(
        split, mapper_factory=mapper_factory, scaler_factory=scaler_factory
    )
    train_distribution = _class_distribution(split.train_targets)
    test_distribution = _class_distribution(split.test_targets)
    results = []
    for spec in specs:
        degree = _model_degree(spec.name, dataset_name)
        train_features, test_features, names, _, _ = spaces[degree]
        model = spec.factory(component_seeds.model)
        fit_start = time.perf_counter()
        model.fit(train_features, split.train_targets)
        fit_duration = time.perf_counter() - fit_start
        predict_start = time.perf_counter()
        predictions = np.asarray(model.predict(test_features))
        probability_matrix = np.asarray(model.predict_proba(test_features))
        if probability_matrix.ndim != 2 or probability_matrix.shape[1] != 2:
            raise ValueError(f"{spec.name}.predict_proba must return two columns")
        probabilities = probability_matrix[:, 1]
        predict_duration = time.perf_counter() - predict_start
        metrics = evaluate_binary_classification(
            split.test_targets,
            predictions,
            scores=probabilities,
            probabilities=probabilities,
        )
        results.append(
            RepresentationRun(
                experiment_seed=int(experiment_seed),
                dataset_name=dataset_name,
                dataset_parameters=dict(dataset_parameters),
                component_seeds=component_seeds,
                model_name=spec.name,
                model_parameters=dict(spec.parameters),
                preprocessing_name=_preprocessing_name(spec.name, degree),
                feature_degree=degree,
                feature_names=names,
                train_indices=tuple(int(value) for value in split.train_indices),
                test_indices=tuple(int(value) for value in split.test_indices),
                train_class_distribution=train_distribution,
                test_class_distribution=test_distribution,
                metrics=metrics,
                fit_duration=float(fit_duration),
                predict_duration=float(predict_duration),
                learned_parameter_count=_parameter_count(model),
                final_train_loss=_loss_tail(model, "train_loss"),
                final_validation_loss=_loss_tail(model, "validation_loss"),
            )
        )
    return tuple(results)


COMPARISON_PAIRS = (
    ("raw_logistic", "raw_numpy_mlp"),
    ("polynomial_degree_2_logistic", "raw_numpy_mlp"),
    ("polynomial_degree_3_logistic", "raw_numpy_mlp"),
    ("geometry_informed_logistic", "raw_numpy_mlp"),
    ("raw_logistic", "polynomial_degree_2_logistic"),
    ("raw_logistic", "polynomial_degree_3_logistic"),
)


def run_representation_benchmark(
    *,
    experiment_seeds: Sequence[int] = tuple(range(20)),
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    bootstrap_resamples: int = 10_000,
    mlp_configuration: Mapping[str, object] | None = None,
    model_specs: Sequence[BenchmarkModelSpec] | None = None,
    dataset_specs: Sequence[DatasetSpec] | None = None,
    test_size: float = 0.3,
):
    """Run representation benchmark."""
    seeds = tuple(int(seed) for seed in experiment_seeds)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("experiment_seeds must be non-empty and unique")
    mlp_parameters = fixed_mlp_configuration(
        **({} if mlp_configuration is None else dict(mlp_configuration))
    )
    specs = tuple(
        default_representation_model_specs(mlp_parameters)
        if model_specs is None
        else model_specs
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
                evaluate_representations_on_split(
                    split=split,
                    experiment_seed=experiment_seed,
                    dataset_name=dataset.name,
                    dataset_parameters=dataset.parameters,
                    component_seeds=component_seeds,
                    model_specs=specs,
                )
            )
    ordered = tuple(
        sorted(runs, key=lambda run: (run.dataset_name, run.experiment_seed, run.model_name))
    )
    summaries = aggregate_metric_summaries(ordered)
    comparisons = build_paired_comparisons(
        ordered,
        pairs=COMPARISON_PAIRS,
        metrics=("balanced_accuracy", "roc_auc", "pr_auc", "log_loss"),
        bootstrap_seed=bootstrap_seed,
        bootstrap_resamples=bootstrap_resamples,
    )
    return RepresentationBenchmarkResult(
        experiment_seeds=seeds,
        runs=ordered,
        summaries=summaries,
        paired_comparisons=comparisons,
        dataset_parameters={dataset.name: dict(dataset.parameters) for dataset in datasets},
        model_configurations={spec.name: dict(spec.parameters) for spec in specs},
        mlp_configuration=mlp_parameters,
    )


def build_representation_metadata(
    benchmark,
    *,
    bootstrap_seed,
    bootstrap_resamples,
):
    """Build representation metadata."""
    hidden_units = int(benchmark.mlp_configuration["hidden_units"])
    parameter_count = 2 * hidden_units + hidden_units + hidden_units + 1
    return {
        "commit_hash": _git_commit_hash(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
        "command_python": Path(sys.executable).name,
        "seed_count": len(benchmark.experiment_seeds),
        "experiment_seeds": list(benchmark.experiment_seeds),
        "development_seeds": [],
        "dataset_parameters": benchmark.dataset_parameters,
        "split": {"train_fraction": 0.7, "test_fraction": 0.3},
        "model_configurations": benchmark.model_configurations,
        "mlp_architecture": {
            "input_features": 2,
            "hidden_layers": 1,
            "hidden_units": hidden_units,
            "activation": benchmark.mlp_configuration["activation"],
            "output_units": 1,
            "parameter_count": parameter_count,
            "input_initialization": (
                "Xavier uniform"
                if benchmark.mlp_configuration["activation"] == "tanh"
                else "He normal"
            ),
            "output_initialization": "Xavier uniform",
            "bias_initialization": "zeros",
        },
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_resamples": bootstrap_resamples,
        "geometry_informed_degrees": GEOMETRY_DEGREES,
        "preprocessing_contracts": {
            "raw": "fit one scaler on raw outer train; shared by raw logistic and raw MLP",
            "polynomial": "fit mapper on outer train, then a separate scaler per mapped space",
            "outer_test": "transform and evaluate only; never fit or select configuration",
        },
    }


def _representative_context(dataset_name, mlp_configuration):
    datasets = default_feature_mapping_dataset_specs()
    dataset_index = next(i for i, item in enumerate(datasets) if item.name == dataset_name)
    dataset = datasets[dataset_index]
    seeds = derive_component_seeds(0, dataset_index)
    features, targets = dataset.generator(
        **dict(dataset.parameters), random_state=seeds.dataset
    )
    split = stratified_train_test_split(
        features, targets, test_size=0.3, random_state=seeds.split
    )
    spaces = _prepare_feature_spaces(split)
    logistic_parameters = {
        "learning_rate": 0.1,
        "epochs": 100,
        "batch_size": 32,
        "l2_strength": 0.0,
        "momentum": 0.0,
        "random_state": seeds.model,
    }
    raw_model = LogisticRegressionFromScratch(**logistic_parameters).fit(
        spaces[1][0], split.train_targets
    )
    geometry_degree = GEOMETRY_DEGREES[dataset_name]
    manual_model = LogisticRegressionFromScratch(**logistic_parameters).fit(
        spaces[geometry_degree][0], split.train_targets
    )
    mlp_model = MLPBinaryClassifierFromScratch(
        **dict(mlp_configuration), random_state=seeds.model
    ).fit(spaces[1][0], split.train_targets)
    return {
        "split": split,
        "spaces": spaces,
        "raw_model": raw_model,
        "manual_model": manual_model,
        "manual_degree": geometry_degree,
        "mlp_model": mlp_model,
    }


def _save_metric_plots(benchmark, figures, show):
    import matplotlib.pyplot as plt

    model_order = (
        "majority_dummy",
        "raw_logistic",
        "polynomial_degree_2_logistic",
        "polynomial_degree_3_logistic",
        "geometry_informed_logistic",
        "raw_numpy_mlp",
    )
    for metric, title, filename in (
        ("balanced_accuracy", "Balanced accuracy by representation", "balanced_accuracy_by_model.png"),
        ("roc_auc", "ROC-AUC by representation", "roc_auc_by_model.png"),
        ("pr_auc", "PR-AUC by representation", "pr_auc_by_model.png"),
    ):
        groups, labels = [], []
        for dataset_name in sorted({run.dataset_name for run in benchmark.runs}):
            for model_name in model_order:
                values = [
                    getattr(run.metrics, metric)
                    for run in benchmark.runs
                    if run.dataset_name == dataset_name and run.model_name == model_name
                ]
                if values:
                    groups.append(values)
                    labels.append(f"{dataset_name}\n{model_name}")
        figure, axis = plt.subplots(figsize=(20, 7))
        axis.boxplot(groups, tick_labels=labels)
        axis.set_title(title)
        axis.set_xlabel("Dataset and model")
        axis.set_ylabel(metric.replace("_", " ").upper())
        axis.tick_params(axis="x", labelrotation=55)
        axis.grid(axis="y", alpha=0.3)
        figure.tight_layout()
        figure.savefig(figures / filename, dpi=150)
        if show:
            plt.show()
        plt.close(figure)


def _save_paired_plot(benchmark, path, show):
    import matplotlib.pyplot as plt

    comparisons = [
        item
        for item in benchmark.paired_comparisons
        if item.reference_model == "raw_logistic"
        and item.candidate_model == "raw_numpy_mlp"
        and item.metric == "balanced_accuracy"
    ]
    figure, axis = plt.subplots(figsize=(10, 7))
    axis.boxplot(
        [item.paired_differences for item in comparisons],
        tick_labels=[item.dataset_name for item in comparisons],
    )
    axis.axhline(0.0)
    axis.set_title("Paired balanced accuracy: raw NumPy MLP minus raw logistic")
    axis.set_xlabel("Dataset")
    axis.set_ylabel("Paired difference")
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(figure)


def _save_training_curve(dataset_name, context, path, show):
    import matplotlib.pyplot as plt

    losses = context["mlp_model"].history_["train_loss"]
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.plot(np.arange(1, len(losses) + 1), losses)
    axis.set_title(f"NumPy MLP training loss — {dataset_name}")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("BCE from logits + L2")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(figure)


def _grid_for_split(split):
    all_features = np.vstack((split.train_features, split.test_features))
    lower = np.min(all_features, axis=0) - 0.15
    upper = np.max(all_features, axis=0) + 0.15
    first, second = np.meshgrid(
        np.linspace(lower[0], upper[0], 250),
        np.linspace(lower[1], upper[1], 250),
    )
    return first, second, np.column_stack((first.ravel(), second.ravel()))


def _save_boundary(dataset_name, context, model_kind, path, show):
    import matplotlib.pyplot as plt

    split = context["split"]
    first, second, grid = _grid_for_split(split)
    if model_kind == "raw_logistic":
        model = context["raw_model"]
        scaler = context["spaces"][1][4]
        grid_input = scaler.transform(grid)
        label = "raw logistic"
    elif model_kind == "manual_logistic":
        degree = context["manual_degree"]
        model = context["manual_model"]
        mapper = context["spaces"][degree][3]
        scaler = context["spaces"][degree][4]
        grid_input = scaler.transform(mapper.transform(grid)) if mapper else scaler.transform(grid)
        label = f"geometry-informed logistic (degree {degree})"
    else:
        model = context["mlp_model"]
        scaler = context["spaces"][1][4]
        grid_input = scaler.transform(grid)
        label = "raw NumPy MLP"
    predictions = model.predict(grid_input).reshape(first.shape)
    figure, axis = plt.subplots(figsize=(8, 7))
    axis.contourf(first, second, predictions, alpha=0.25)
    points = axis.scatter(
        split.test_features[:, 0], split.test_features[:, 1], c=split.test_targets
    )
    axis.set_title(f"{dataset_name} — {label}")
    axis.set_xlabel("x1")
    axis.set_ylabel("x2")
    axis.legend(*points.legend_elements(), title="Class")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(figure)


def _save_hidden_units(context, figures, show):
    import matplotlib.pyplot as plt

    split = context["split"]
    first, second, grid = _grid_for_split(split)
    scaler = context["spaces"][1][4]
    hidden = context["mlp_model"].hidden_representation(scaler.transform(grid))
    for unit in range(min(4, hidden.shape[1])):
        figure, axis = plt.subplots(figsize=(8, 7))
        field = axis.contourf(first, second, hidden[:, unit].reshape(first.shape))
        points = axis.scatter(
            split.test_features[:, 0], split.test_features[:, 1], c=split.test_targets
        )
        axis.set_title(
            f"XOR hidden unit {unit:02d} — {context['mlp_model'].activation_} activation"
        )
        axis.set_xlabel("x1")
        axis.set_ylabel("x2")
        axis.legend(*points.legend_elements(), title="Class")
        figure.colorbar(field, ax=axis, label="Activation")
        figure.tight_layout()
        figure.savefig(figures / f"hidden_unit_{unit:02d}_xor.png", dpi=150)
        if show:
            plt.show()
        plt.close(figure)


def _save_plots(benchmark, figures, show):
    _save_metric_plots(benchmark, figures, show)
    _save_paired_plot(benchmark, figures / "paired_mlp_vs_raw_logistic.png", show)
    contexts = {
        dataset: _representative_context(dataset, benchmark.mlp_configuration)
        for dataset in ("gaussian_blobs", "xor", "circle", "moons")
    }
    for dataset, context in contexts.items():
        short = "gaussian" if dataset == "gaussian_blobs" else dataset
        _save_training_curve(
            short, context, figures / f"training_loss_{short}.png", show
        )
    for dataset in ("xor", "circle", "moons"):
        context = contexts[dataset]
        for kind, name in (
            ("raw_logistic", "raw_logistic"),
            ("manual_logistic", "manual_logistic"),
            ("numpy_mlp", "numpy_mlp"),
        ):
            _save_boundary(
                dataset,
                context,
                kind,
                figures / f"decision_boundary_{name}_{dataset}.png",
                show,
            )
    _save_hidden_units(contexts["xor"], figures, show)


def save_representation_results(
    benchmark,
    metadata,
    output_directory,
    *,
    create_plots=True,
    show=False,
):
    """Save representation results."""
    output_path = Path(output_directory)
    tables = output_path / "tables"
    figures = output_path / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    if create_plots:
        figures.mkdir(parents=True, exist_ok=True)
    _write_csv(
        tables / PER_RUN_METRICS_FILENAME,
        PER_RUN_COLUMNS,
        (run.to_row() for run in benchmark.runs),
    )
    _write_csv(
        tables / METRIC_SUMMARY_FILENAME,
        METRIC_SUMMARY_COLUMNS,
        (summary.to_row() for summary in benchmark.summaries),
    )
    _write_csv(
        tables / PAIRED_COMPARISONS_FILENAME,
        PAIRED_COMPARISON_COLUMNS,
        (comparison.to_row() for comparison in benchmark.paired_comparisons),
    )
    with (tables / EXPERIMENT_METADATA_FILENAME).open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, default=_json_default, indent=2, sort_keys=True)
        handle.write("\n")
    if create_plots:
        _save_plots(benchmark, figures, show)
