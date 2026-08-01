"""Exact and repeated CPU-float64 parity evaluation for NumPy and PyTorch MLPs."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier

try:
    import torch
except ImportError as error:
    raise ImportError(
        "Install the PyTorch extra with `pip install -e '.[torch]'`."
    ) from error

from .evaluation import (
    METRIC_SUMMARY_COLUMNS,
    PAIRED_COMPARISON_COLUMNS,
    AggregatedMetric,
    ComponentSeeds,
    PairedComparison,
    _git_commit_hash,
    _json_text,
    _learned_parameter_count,
    _write_csv,
    aggregate_metric_summaries,
    build_paired_comparisons,
    derive_component_seeds,
)
from .feature_mapping_evaluation import default_feature_mapping_dataset_specs
from .metrics import BinaryClassificationMetrics, evaluate_binary_classification
from .model_selection import stratified_train_test_split
from .models import LogisticRegressionFromScratch, MLPBinaryClassifierFromScratch
from .representation_evaluation import GEOMETRY_DEGREES, _prepare_feature_spaces
from .torch_models import TorchMLPBinaryClassifier, TorchMLPNetwork
from .torch_models.parity import (
    copy_numpy_parameters_to_torch,
    copy_torch_parameters_to_numpy,
    numpy_parameter_state,
    torch_binary_objective,
    torch_parameter_state,
)


EXACT_FORWARD_FILENAME = "exact_forward_parity.csv"
EXACT_LOSS_FILENAME = "exact_loss_parity.csv"
EXACT_GRADIENT_FILENAME = "exact_gradient_parity.csv"
EXACT_UPDATE_FILENAME = "exact_update_parity.csv"
PER_RUN_METRICS_FILENAME = "per_run_metrics.csv"
METRIC_SUMMARY_FILENAME = "metric_summary.csv"
PAIRED_COMPARISONS_FILENAME = "paired_comparisons.csv"
EXPERIMENT_METADATA_FILENAME = "experiment_metadata.json"
DEFAULT_BOOTSTRAP_SEED = 20_240_701

PARITY_COLUMNS = (
    "activation",
    "l2_strength",
    "component",
    "maximum_absolute_difference",
    "maximum_relative_difference",
    "tolerance",
    "passed",
)

PER_RUN_COLUMNS = (
    "experiment_seed",
    "dataset_name",
    "dataset_seed",
    "split_seed",
    "model_seed",
    "dataset_parameters",
    "model_name",
    "framework",
    "model_parameters",
    "preprocessing_name",
    "feature_degree",
    "feature_names",
    "initialization_fingerprint",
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
)


@dataclass(frozen=True)
class TorchParityModelSpec:
    """Store torch parity model spec values."""
    name: str
    framework: str
    parameters: Mapping[str, object]


@dataclass(frozen=True)
class ExactParityRow:
    """Store exact parity row values."""
    activation: str
    l2_strength: float
    component: str
    maximum_absolute_difference: float
    maximum_relative_difference: float
    tolerance: float
    passed: bool

    def to_row(self):
        return {
            "activation": self.activation,
            "l2_strength": self.l2_strength,
            "component": self.component,
            "maximum_absolute_difference": self.maximum_absolute_difference,
            "maximum_relative_difference": self.maximum_relative_difference,
            "tolerance": self.tolerance,
            "passed": "true" if self.passed else "false",
        }


@dataclass(frozen=True)
class TorchParityRun:
    """Store torch parity run values."""
    experiment_seed: int
    dataset_name: str
    dataset_parameters: Mapping[str, object]
    component_seeds: ComponentSeeds
    model_name: str
    framework: str
    model_parameters: Mapping[str, object]
    preprocessing_name: str
    feature_degree: int
    feature_names: tuple[str, ...]
    initialization_fingerprint: str
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    train_class_distribution: tuple[int, int]
    test_class_distribution: tuple[int, int]
    metrics: BinaryClassificationMetrics
    fit_duration: float
    predict_duration: float
    learned_parameter_count: int | None
    final_train_loss: float | None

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
            "framework": self.framework,
            "model_parameters": _json_text(self.model_parameters),
            "preprocessing_name": self.preprocessing_name,
            "feature_degree": self.feature_degree,
            "feature_names": _json_text(self.feature_names),
            "initialization_fingerprint": self.initialization_fingerprint,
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
        }
        return {column: values[column] for column in PER_RUN_COLUMNS}


@dataclass(frozen=True)
class TorchParityBenchmarkResult:
    """Store torch parity benchmark result values."""
    experiment_seeds: tuple[int, ...]
    runs: tuple[TorchParityRun, ...]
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


def default_torch_parity_model_specs(mlp_configuration=None):
    """Return default torch parity model specs."""
    mlp = fixed_mlp_configuration(
        **({} if mlp_configuration is None else dict(mlp_configuration))
    )
    logistic = {
        "learning_rate": 0.1,
        "epochs": 100,
        "batch_size": 32,
        "l2_strength": 0.0,
        "momentum": 0.0,
        "warm_start": False,
    }
    return (
        TorchParityModelSpec("majority_dummy", "baseline", {"strategy": "most_frequent"}),
        TorchParityModelSpec("raw_logistic", "numpy", logistic),
        TorchParityModelSpec("geometry_informed_logistic", "numpy", logistic),
        TorchParityModelSpec("raw_numpy_mlp", "numpy", mlp),
        TorchParityModelSpec("raw_torch_mlp", "torch", mlp),
    )


def _fixed_numpy_model(activation, l2_strength):
    model = MLPBinaryClassifierFromScratch(
        hidden_units=2,
        activation=activation,
        learning_rate=0.1,
        max_epochs=1,
        batch_size=None,
        l2_strength=l2_strength,
        shuffle=False,
        random_state=3,
    )
    model._initialize_parameters(2)
    model.weights_input_hidden_ = np.array([[0.7, -0.4], [0.2, 0.6]])
    model.bias_hidden_ = np.array([0.5, 0.7])
    model.weights_hidden_output_ = np.array([[0.3], [-0.8]])
    model.bias_output_ = np.array([0.2])
    return model


def _fixed_batch():
    return (
        np.array([[0.2, -0.4], [1.0, 0.5], [-0.5, 0.8]], dtype=np.float64),
        np.array([0, 1, 1]),
    )


def _difference_row(activation, l2_strength, component, left, right, tolerance):
    left_array = np.asarray(left, dtype=np.float64)
    right_array = np.asarray(right, dtype=np.float64)
    absolute = np.abs(left_array - right_array)
    maximum_absolute = float(np.max(absolute)) if absolute.size else 0.0
    denominator = np.maximum(1e-15, np.abs(left_array) + np.abs(right_array))
    maximum_relative = float(np.max(absolute / denominator)) if absolute.size else 0.0
    return ExactParityRow(
        activation=activation,
        l2_strength=float(l2_strength),
        component=component,
        maximum_absolute_difference=maximum_absolute,
        maximum_relative_difference=maximum_relative,
        tolerance=float(tolerance),
        passed=bool(maximum_absolute <= tolerance),
    )


def run_exact_parity_checks():
    """Run exact parity checks."""
    features, targets = _fixed_batch()
    torch_features = torch.as_tensor(features, dtype=torch.float64, device="cpu")
    torch_targets = torch.as_tensor(targets, dtype=torch.float64, device="cpu")
    forward_rows, loss_rows, gradient_rows, update_rows = [], [], [], []
    for activation in ("tanh", "relu"):
        for l2_strength in (0.0, 0.2):
            numpy_model = _fixed_numpy_model(activation, l2_strength)
            network = TorchMLPNetwork(2, 2, activation=activation, random_state=91)
            copy_numpy_parameters_to_torch(numpy_model, network)
            numpy_logits, cache = numpy_model._forward_with_cache(features)
            torch_hidden_pre = network.input_hidden(torch_features)
            torch_hidden = network.hidden_representation(torch_features)
            torch_logits = network(torch_features)
            torch_probabilities = torch.sigmoid(torch_logits)
            if l2_strength == 0.0:
                for component, left, right in (
                    ("hidden_pre_activation", cache["hidden_pre_activation"], torch_hidden_pre.detach().numpy()),
                    ("hidden_activation", cache["hidden_activation"], torch_hidden.detach().numpy()),
                    ("logits", numpy_logits, torch_logits.detach().numpy()),
                    ("probabilities", cache["probabilities"], torch_probabilities.detach().numpy()),
                    ("predictions", numpy_model.predict(features), (torch_logits.detach().numpy() >= 0.0).astype(int)),
                ):
                    forward_rows.append(
                        _difference_row(activation, 0.0, component, left, right, 1e-12)
                    )

            numpy_loss, numpy_gradients = numpy_model._loss_and_gradients(
                features, targets
            )
            torch_loss = torch_binary_objective(
                network, torch_logits, torch_targets, l2_strength
            )
            loss_rows.append(
                _difference_row(
                    activation,
                    l2_strength,
                    "objective",
                    [numpy_loss],
                    [torch_loss.item()],
                    1e-12,
                )
            )
            network.zero_grad(set_to_none=True)
            torch_loss.backward()
            torch_gradients = {
                "W1": network.input_hidden.weight.grad.T.detach().numpy(),
                "b1": network.input_hidden.bias.grad.detach().numpy(),
                "W2": network.hidden_output.weight.grad.T.detach().numpy(),
                "b2": network.hidden_output.bias.grad.detach().numpy(),
            }
            numpy_gradient_values = {
                "W1": numpy_gradients["weights_input_hidden"],
                "b1": numpy_gradients["bias_hidden"],
                "W2": numpy_gradients["weights_hidden_output"],
                "b2": numpy_gradients["bias_output"],
            }
            for component in ("W1", "b1", "W2", "b2"):
                gradient_rows.append(
                    _difference_row(
                        activation,
                        l2_strength,
                        component,
                        numpy_gradient_values[component],
                        torch_gradients[component],
                        1e-10,
                    )
                )

            optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
            numpy_model._apply_gradients(numpy_gradients)
            optimizer.step()
            torch_state = torch_parameter_state(network)
            numpy_state = numpy_parameter_state(numpy_model)
            state_names = {
                "W1": "weights_input_hidden",
                "b1": "bias_hidden",
                "W2": "weights_hidden_output",
                "b2": "bias_output",
            }
            for component, state_name in state_names.items():
                update_rows.append(
                    _difference_row(
                        activation,
                        l2_strength,
                        f"one_step_{component}",
                        numpy_state[state_name],
                        torch_state[state_name],
                        1e-14,
                    )
                )

    extreme_logits = np.array([-1000.0, 1000.0])
    extreme_targets = np.array([0.0, 1.0])
    numpy_extreme = MLPBinaryClassifierFromScratch._binary_cross_entropy_from_logits(
        extreme_targets, extreme_logits
    )
    torch_extreme = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.as_tensor(extreme_logits),
        torch.as_tensor(extreme_targets),
        reduction="mean",
    ).item()
    loss_rows.append(
        _difference_row(
            "not_applicable",
            0.0,
            "extreme_logits_bce",
            [numpy_extreme],
            [torch_extreme],
            1e-12,
        )
    )

    numpy_model = _fixed_numpy_model("tanh", 0.2)
    network = TorchMLPNetwork(2, 2, activation="tanh", random_state=91)
    copy_numpy_parameters_to_torch(numpy_model, network)
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    for _ in range(10):
        _, gradients = numpy_model._loss_and_gradients(features, targets)
        numpy_model._apply_gradients(gradients)
        optimizer.zero_grad(set_to_none=True)
        loss = torch_binary_objective(
            network, network(torch_features), torch_targets, 0.2
        )
        loss.backward()
        optimizer.step()
    numpy_state = numpy_parameter_state(numpy_model)
    torch_state = torch_parameter_state(network)
    for component, state_name in {
        "W1": "weights_input_hidden",
        "b1": "bias_hidden",
        "W2": "weights_hidden_output",
        "b2": "bias_output",
    }.items():
        update_rows.append(
            _difference_row(
                "tanh", 0.2, f"ten_step_{component}",
                numpy_state[state_name], torch_state[state_name], 1e-13
            )
        )
    update_rows.append(
        _difference_row(
            "tanh", 0.2, "ten_step_logits",
            numpy_model.decision_function(features),
            network(torch_features).detach().numpy(), 1e-13
        )
    )
    update_rows.append(
        _difference_row(
            "tanh", 0.2, "ten_step_objective",
            [numpy_model._objective(features, targets)],
            [torch_binary_objective(network, network(torch_features), torch_targets, 0.2).item()],
            1e-13
        )
    )
    return {
        "forward": tuple(forward_rows),
        "loss": tuple(loss_rows),
        "gradient": tuple(gradient_rows),
        "update": tuple(update_rows),
    }


def _class_distribution(targets):
    targets = np.asarray(targets)
    return int(np.count_nonzero(targets == 0)), int(np.count_nonzero(targets == 1))


def _state_fingerprint(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode("utf-8"))
        digest.update(np.asarray(state[name], dtype=np.float64).tobytes())
    return digest.hexdigest()


def _initial_numpy_state(configuration, model_seed):
    model = MLPBinaryClassifierFromScratch(
        **dict(configuration), random_state=model_seed
    )
    model._initialize_parameters(2)
    return numpy_parameter_state(model)


def _evaluate_model(model, train_features, train_targets, test_features, test_targets):
    fit_start = time.perf_counter()
    model.fit(train_features, train_targets)
    fit_duration = time.perf_counter() - fit_start
    predict_start = time.perf_counter()
    predictions = np.asarray(model.predict(test_features))
    probability_matrix = np.asarray(model.predict_proba(test_features))
    probabilities = probability_matrix[:, 1]
    predict_duration = time.perf_counter() - predict_start
    metrics = evaluate_binary_classification(
        test_targets,
        predictions,
        scores=probabilities,
        probabilities=probabilities,
    )
    history = getattr(model, "history_", None)
    final_loss = (
        float(history["train_loss"][-1])
        if history and history.get("train_loss")
        else None
    )
    parameter_count = (
        int(model.number_of_parameters_)
        if hasattr(model, "number_of_parameters_")
        else _learned_parameter_count(model)
    )
    return metrics, fit_duration, predict_duration, parameter_count, final_loss


COMPARISON_PAIRS = (
    ("raw_numpy_mlp", "raw_torch_mlp"),
    ("raw_logistic", "raw_torch_mlp"),
    ("geometry_informed_logistic", "raw_torch_mlp"),
    ("geometry_informed_logistic", "raw_numpy_mlp"),
)


def run_torch_parity_benchmark(
    *,
    experiment_seeds: Sequence[int] = tuple(range(20)),
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    bootstrap_resamples: int = 10_000,
    mlp_configuration: Mapping[str, object] | None = None,
):
    """Run torch parity benchmark."""
    seeds = tuple(int(seed) for seed in experiment_seeds)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("experiment_seeds must be non-empty and unique")
    mlp = fixed_mlp_configuration(
        **({} if mlp_configuration is None else dict(mlp_configuration))
    )
    specs = default_torch_parity_model_specs(mlp)
    spec_lookup = {spec.name: spec for spec in specs}
    datasets = default_feature_mapping_dataset_specs()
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
                test_size=0.3,
                random_state=component_seeds.split,
            )
            spaces = _prepare_feature_spaces(split)
            initial_state = _initial_numpy_state(mlp, component_seeds.model)
            fingerprint = _state_fingerprint(initial_state)
            logistic_parameters = dict(spec_lookup["raw_logistic"].parameters)
            models = (
                (
                    "majority_dummy",
                    DummyClassifier(strategy="most_frequent"),
                    1,
                    spaces[1],
                    "",
                ),
                (
                    "raw_logistic",
                    LogisticRegressionFromScratch(
                        **logistic_parameters, random_state=component_seeds.model
                    ),
                    1,
                    spaces[1],
                    "",
                ),
                (
                    "geometry_informed_logistic",
                    LogisticRegressionFromScratch(
                        **logistic_parameters, random_state=component_seeds.model
                    ),
                    GEOMETRY_DEGREES[dataset.name],
                    spaces[GEOMETRY_DEGREES[dataset.name]],
                    "",
                ),
                (
                    "raw_numpy_mlp",
                    MLPBinaryClassifierFromScratch(
                        **mlp, random_state=component_seeds.model
                    ),
                    1,
                    spaces[1],
                    fingerprint,
                ),
                (
                    "raw_torch_mlp",
                    TorchMLPBinaryClassifier(
                        **mlp, random_state=component_seeds.model
                    )._set_initial_parameter_state(initial_state),
                    1,
                    spaces[1],
                    fingerprint,
                ),
            )
            for model_name, model, degree, space, initial_fingerprint in models:
                train_features, test_features, feature_names, _, _ = space
                metrics, fit_duration, predict_duration, parameter_count, final_loss = _evaluate_model(
                    model,
                    train_features,
                    split.train_targets,
                    test_features,
                    split.test_targets,
                )
                spec = spec_lookup[model_name]
                runs.append(
                    TorchParityRun(
                        experiment_seed=int(experiment_seed),
                        dataset_name=dataset.name,
                        dataset_parameters=dict(dataset.parameters),
                        component_seeds=component_seeds,
                        model_name=model_name,
                        framework=spec.framework,
                        model_parameters=dict(spec.parameters),
                        preprocessing_name=(
                            "raw_scaled"
                            if degree == 1
                            else f"polynomial_degree_{degree}_scaled"
                        ),
                        feature_degree=degree,
                        feature_names=tuple(str(value) for value in feature_names),
                        initialization_fingerprint=initial_fingerprint,
                        train_indices=tuple(int(value) for value in split.train_indices),
                        test_indices=tuple(int(value) for value in split.test_indices),
                        train_class_distribution=_class_distribution(split.train_targets),
                        test_class_distribution=_class_distribution(split.test_targets),
                        metrics=metrics,
                        fit_duration=float(fit_duration),
                        predict_duration=float(predict_duration),
                        learned_parameter_count=parameter_count,
                        final_train_loss=final_loss,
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
    return TorchParityBenchmarkResult(
        experiment_seeds=seeds,
        runs=ordered,
        summaries=summaries,
        paired_comparisons=comparisons,
        dataset_parameters={dataset.name: dict(dataset.parameters) for dataset in datasets},
        model_configurations={spec.name: dict(spec.parameters) for spec in specs},
        mlp_configuration=mlp,
    )


def build_torch_parity_metadata(benchmark, *, bootstrap_seed, bootstrap_resamples):
    """Build torch parity metadata."""
    hidden_units = int(benchmark.mlp_configuration["hidden_units"])
    return {
        "commit_hash": _git_commit_hash(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "sklearn_version": sklearn.__version__,
        "cpu": {"machine": platform.machine(), "processor": platform.processor()},
        "dtype": "float64",
        "device": "cpu",
        "default_torch_dtype": str(torch.get_default_dtype()),
        "experiment_seeds": list(benchmark.experiment_seeds),
        "dataset_parameters": benchmark.dataset_parameters,
        "split": {"train_count": 350, "test_count": 150},
        "model_configurations": benchmark.model_configurations,
        "architecture": {
            "input_features": 2,
            "hidden_layers": 1,
            "hidden_units": hidden_units,
            "activation": benchmark.mlp_configuration["activation"],
            "output_units": 1,
            "parameter_count": 4 * hidden_units + 1,
        },
        "initialization": "shared NumPy Xavier/He state copied into PyTorch before fit",
        "parameter_mapping": "Torch Linear weights are transposes of NumPy W1 and W2",
        "objective": "mean BCE-with-logits plus explicit weights-only L2",
        "l2": "0.5*l2_strength*(sum(W1^2)+sum(W2^2)); biases excluded",
        "optimizer": "SGD without momentum, dampening, weight_decay, or Nesterov",
        "batch_order_protocol": "shared initialization; framework-local deterministic batch RNG; exact trajectories use fixed full batches",
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_resamples": bootstrap_resamples,
        "import_paths": {
            "numpy_mlp": "src/linear_to_neural/models/mlp.py",
            "torch_mlp": "src/linear_to_neural/torch_models/mlp.py",
        },
        "source_root": "src",
        "python_executable": Path(sys.executable).name,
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
    initial_state = _initial_numpy_state(mlp_configuration, seeds.model)
    numpy_model = MLPBinaryClassifierFromScratch(
        **dict(mlp_configuration), random_state=seeds.model
    ).fit(spaces[1][0], split.train_targets)
    torch_model = TorchMLPBinaryClassifier(
        **dict(mlp_configuration), random_state=seeds.model
    )._set_initial_parameter_state(initial_state).fit(spaces[1][0], split.train_targets)
    return split, spaces[1][4], numpy_model, torch_model


def _save_metric_plots(benchmark, figures, show):
    import matplotlib.pyplot as plt

    model_order = (
        "majority_dummy",
        "raw_logistic",
        "geometry_informed_logistic",
        "raw_numpy_mlp",
        "raw_torch_mlp",
    )
    for metric, filename in (
        ("balanced_accuracy", "balanced_accuracy_numpy_vs_torch.png"),
        ("roc_auc", "roc_auc_numpy_vs_torch.png"),
        ("pr_auc", "pr_auc_numpy_vs_torch.png"),
        ("log_loss", "log_loss_numpy_vs_torch.png"),
    ):
        groups, labels = [], []
        for dataset in sorted({run.dataset_name for run in benchmark.runs}):
            for model in model_order:
                values = [
                    getattr(run.metrics, metric)
                    for run in benchmark.runs
                    if run.dataset_name == dataset and run.model_name == model
                ]
                if values:
                    groups.append(values)
                    labels.append(f"{dataset}\n{model}")
        figure, axis = plt.subplots(figsize=(18, 7))
        axis.boxplot(groups, tick_labels=labels)
        axis.set_title(f"NumPy/PyTorch comparison — {metric.replace('_', ' ')}")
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

    selected = [
        item
        for item in benchmark.paired_comparisons
        if item.reference_model == "raw_numpy_mlp"
        and item.candidate_model == "raw_torch_mlp"
        and item.metric == "balanced_accuracy"
    ]
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.boxplot(
        [item.paired_differences for item in selected],
        tick_labels=[item.dataset_name for item in selected],
    )
    axis.axhline(0.0)
    axis.set_title("Paired balanced accuracy: Torch MLP minus NumPy MLP")
    axis.set_xlabel("Dataset")
    axis.set_ylabel("Paired difference")
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(figure)


def _save_training_curve(model, title, path, show):
    import matplotlib.pyplot as plt

    losses = model.history_["train_loss"]
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.plot(np.arange(1, len(losses) + 1), losses)
    axis.set_title(title)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Full-train objective")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(figure)


def _save_boundary(dataset_name, framework, context, path, show):
    import matplotlib.pyplot as plt

    split, scaler, numpy_model, torch_model = context
    model = numpy_model if framework == "numpy" else torch_model
    all_features = np.vstack((split.train_features, split.test_features))
    all_targets = np.concatenate((split.train_targets, split.test_targets))
    padding = 0.25
    x_values = np.linspace(all_features[:, 0].min() - padding, all_features[:, 0].max() + padding, 250)
    y_values = np.linspace(all_features[:, 1].min() - padding, all_features[:, 1].max() + padding, 250)
    grid_x, grid_y = np.meshgrid(x_values, y_values)
    grid = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    probabilities = model.predict_proba(scaler.transform(grid))[:, 1].reshape(grid_x.shape)
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.contourf(grid_x, grid_y, probabilities, levels=20, alpha=0.5)
    axis.contour(grid_x, grid_y, probabilities, levels=[0.5])
    axis.scatter(all_features[:, 0], all_features[:, 1], c=all_targets, s=12)
    axis.set_title(f"{framework.title()} MLP decision boundary — {dataset_name}")
    axis.set_xlabel("x1")
    axis.set_ylabel("x2")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(figure)


def save_torch_parity_results(
    benchmark,
    exact_checks,
    metadata,
    output_dir,
    *,
    create_plots=True,
    show=False,
):
    """Save torch parity results."""
    output = Path(output_dir)
    tables = output / "tables"
    figures = output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    if create_plots:
        figures.mkdir(parents=True, exist_ok=True)
    for filename, key in (
        (EXACT_FORWARD_FILENAME, "forward"),
        (EXACT_LOSS_FILENAME, "loss"),
        (EXACT_GRADIENT_FILENAME, "gradient"),
        (EXACT_UPDATE_FILENAME, "update"),
    ):
        _write_csv(tables / filename, PARITY_COLUMNS, (row.to_row() for row in exact_checks[key]))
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
        json.dump(metadata, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
    if not create_plots:
        return
    _save_metric_plots(benchmark, figures, show)
    _save_paired_plot(
        benchmark,
        figures / "paired_balanced_accuracy_torch_minus_numpy.png",
        show,
    )
    contexts = {}
    for dataset_name in ("xor", "circle", "moons"):
        contexts[dataset_name] = _representative_context(
            dataset_name, benchmark.mlp_configuration
        )
    xor_context = contexts["xor"]
    _save_training_curve(
        xor_context[2],
        "NumPy MLP training loss — XOR (framework-local batch schedule)",
        figures / "training_loss_numpy_xor.png",
        show,
    )
    _save_training_curve(
        xor_context[3],
        "PyTorch MLP training loss — XOR (framework-local batch schedule)",
        figures / "training_loss_torch_xor.png",
        show,
    )
    for dataset_name, context in contexts.items():
        for framework in ("numpy", "torch"):
            _save_boundary(
                dataset_name,
                framework,
                context,
                figures / f"decision_boundary_{framework}_{dataset_name}.png",
                show,
            )


__all__ = [
    "DEFAULT_BOOTSTRAP_SEED",
    "EXACT_FORWARD_FILENAME",
    "EXACT_GRADIENT_FILENAME",
    "EXACT_LOSS_FILENAME",
    "EXACT_UPDATE_FILENAME",
    "build_torch_parity_metadata",
    "default_torch_parity_model_specs",
    "fixed_mlp_configuration",
    "run_exact_parity_checks",
    "run_torch_parity_benchmark",
    "save_torch_parity_results",
]
