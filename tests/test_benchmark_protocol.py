import csv
import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

import linear_to_neural.evaluation as evaluation
from linear_to_neural.evaluation import (
    BENCHMARK_METADATA_FILENAME,
    METRIC_SUMMARY_FILENAME,
    PAIRED_COMPARISONS_FILENAME,
    PER_RUN_COLUMNS,
    PER_RUN_METRICS_FILENAME,
    BenchmarkModelSpec,
    ComponentSeeds,
    MetricSummary,
    aggregate_metric_summaries,
    bootstrap_confidence_interval,
    build_benchmark_metadata,
    build_paired_comparisons,
    default_model_specs,
    derive_component_seeds,
    evaluate_models_on_split,
    run_repeated_benchmark,
    save_benchmark_results,
)
from linear_to_neural.model_selection import stratified_train_test_split
from linear_to_neural.preprocessing import StandardScalerFromScratch


class RecordingEstimator:
    fit_calls = []

    def __init__(self, offset=0.0):
        self.offset = offset

    def fit(self, features, targets):
        type(self).fit_calls.append(
            (np.array(features, copy=True), np.array(targets, copy=True))
        )
        return self

    def decision_function(self, features):
        return np.asarray(features)[:, 0] + self.offset

    def predict(self, features):
        return (self.decision_function(features) >= 0.0).astype(int)


class SpyScaler(StandardScalerFromScratch):
    fit_calls = []

    def fit(self, features):
        type(self).fit_calls.append(np.array(features, copy=True))
        return super().fit(features)


def _tiny_specs():
    return (
        BenchmarkModelSpec(
            name="candidate",
            factory=lambda seed: RecordingEstimator(offset=0.0),
            parameters={"offset": 0.0},
            has_decision_function=True,
        ),
        BenchmarkModelSpec(
            name="reference",
            factory=lambda seed: RecordingEstimator(offset=0.2),
            parameters={"offset": 0.2},
            has_decision_function=True,
        ),
    )


def _split(random_state=7):
    features = np.column_stack(
        (np.linspace(-2.0, 2.0, 40), np.arange(40, dtype=float))
    )
    targets = np.tile([0, 1], 20)
    return stratified_train_test_split(
        features, targets, test_size=0.25, random_state=random_state
    )


def _evaluate(split=None, scaler_factory=StandardScalerFromScratch):
    if split is None:
        split = _split()
    return evaluate_models_on_split(
        split=split,
        experiment_seed=3,
        dataset_name="tiny",
        dataset_parameters={"n_samples": 40},
        component_seeds=ComponentSeeds(dataset=11, split=12, model=13),
        model_specs=_tiny_specs(),
        scaler_factory=scaler_factory,
    )


@pytest.fixture(autouse=True)
def _clear_spies():
    RecordingEstimator.fit_calls.clear()
    SpyScaler.fit_calls.clear()


def test_all_models_in_run_receive_same_train_and_test_indices():
    results = _evaluate()

    assert len({result.train_indices for result in results}) == 1
    assert len({result.test_indices for result in results}) == 1


def test_scaler_is_fit_only_once_on_outer_train():
    split = _split()

    _evaluate(split=split, scaler_factory=SpyScaler)

    assert len(SpyScaler.fit_calls) == 1
    np.testing.assert_array_equal(SpyScaler.fit_calls[0], split.train_features)


def test_outer_test_never_participates_in_model_fit():
    split = _split()
    test_features = split.test_features.copy()
    test_features[:, 0] = 999_999.0
    split = replace(split, test_features=test_features)

    _evaluate(split=split)

    assert all(
        not np.any(features == 999_999.0)
        for features, _ in RecordingEstimator.fit_calls
    )


def test_test_changes_do_not_change_fixed_configuration_or_train_scaling():
    split = _split()
    changed = replace(
        split,
        test_features=split.test_features + 10_000.0,
        test_targets=1 - split.test_targets,
    )

    original_results = _evaluate(split=split, scaler_factory=SpyScaler)
    original_fit = SpyScaler.fit_calls[-1].copy()
    changed_results = _evaluate(split=changed, scaler_factory=SpyScaler)
    changed_fit = SpyScaler.fit_calls[-1].copy()

    assert [result.model_parameters for result in original_results] == [
        result.model_parameters for result in changed_results
    ]
    np.testing.assert_array_equal(original_fit, changed_fit)


def test_same_seed_is_reproducible_and_different_seed_changes_components():
    first = derive_component_seeds(5, dataset_index=1)
    second = derive_component_seeds(5, dataset_index=1)
    different = derive_component_seeds(6, dataset_index=1)

    assert first == second
    assert first != different


def test_repeated_run_reproduces_data_splits_and_metrics():
    first = run_repeated_benchmark(
        experiment_seeds=[5],
        bootstrap_resamples=20,
        model_specs=_tiny_specs(),
    )
    second = run_repeated_benchmark(
        experiment_seeds=[5],
        bootstrap_resamples=20,
        model_specs=_tiny_specs(),
    )

    first_signature = tuple(
        (
            run.dataset_name,
            run.component_seeds,
            run.train_indices,
            run.test_indices,
            run.model_name,
            run.metrics,
        )
        for run in first.runs
    )
    second_signature = tuple(
        (
            run.dataset_name,
            run.component_seeds,
            run.train_indices,
            run.test_indices,
            run.model_name,
            run.metrics,
        )
        for run in second.runs
    )

    assert first_signature == second_signature


def test_different_experiment_seeds_change_dataset_or_split():
    benchmark = run_repeated_benchmark(
        experiment_seeds=[5, 6],
        bootstrap_resamples=20,
        model_specs=_tiny_specs(),
    )
    representative = {
        (run.dataset_name, run.experiment_seed): run
        for run in benchmark.runs
        if run.model_name == "candidate"
    }

    assert any(
        representative[(dataset_name, 5)].component_seeds.dataset
        != representative[(dataset_name, 6)].component_seeds.dataset
        or representative[(dataset_name, 5)].test_indices
        != representative[(dataset_name, 6)].test_indices
        for dataset_name in ("gaussian_blobs", "xor", "circle")
    )


def test_default_benchmark_declares_all_required_reference_models():
    specs = {spec.name: spec for spec in default_model_specs()}

    assert set(specs) == {
        "majority_dummy",
        "custom_logistic",
        "sklearn_logistic",
        "custom_hinge",
        "linear_svc",
        "sklearn_perceptron",
    }
    assert specs["majority_dummy"].has_probabilities
    assert specs["custom_logistic"].has_probabilities
    assert specs["custom_hinge"].has_decision_function
    assert not specs["custom_hinge"].has_probabilities


def test_default_baselines_have_expected_metric_applicability_and_broad_behavior():
    benchmark = run_repeated_benchmark(
        experiment_seeds=[0],
        bootstrap_resamples=20,
    )
    runs = {
        (run.dataset_name, run.model_name): run
        for run in benchmark.runs
    }

    for dataset_name in ("gaussian_blobs", "xor", "circle"):
        for probability_model in (
            "majority_dummy",
            "custom_logistic",
            "sklearn_logistic",
        ):
            assert runs[(dataset_name, probability_model)].metrics.log_loss is not None
        for score_model in (
            "custom_hinge",
            "linear_svc",
            "sklearn_perceptron",
        ):
            metrics = runs[(dataset_name, score_model)].metrics
            assert metrics.roc_auc is not None
            assert metrics.pr_auc is not None
            assert metrics.log_loss is None

    gaussian_custom = runs[("gaussian_blobs", "custom_logistic")].metrics
    gaussian_reference = runs[("gaussian_blobs", "sklearn_logistic")].metrics
    assert gaussian_custom.accuracy >= 0.9
    assert abs(gaussian_custom.accuracy - gaussian_reference.accuracy) <= 0.1
    assert runs[("xor", "custom_logistic")].metrics.balanced_accuracy <= 0.65
    assert runs[("circle", "custom_logistic")].metrics.balanced_accuracy <= 0.65


def test_benchmark_does_not_change_global_numpy_rng():
    state = np.random.get_state()
    before = (state[0], state[1].copy(), state[2], state[3], state[4])

    run_repeated_benchmark(
        experiment_seeds=[0],
        bootstrap_resamples=20,
        model_specs=_tiny_specs(),
    )

    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_per_run_rows_have_stable_schema():
    row = _evaluate()[0].to_row()

    assert tuple(row) == PER_RUN_COLUMNS


def test_aggregation_computes_population_summary():
    results = _evaluate()
    duplicated = tuple(results) + tuple(
        replace(result, experiment_seed=4) for result in results
    )

    summaries = aggregate_metric_summaries(duplicated)
    candidate_accuracy = next(
        summary
        for summary in summaries
        if summary.dataset_name == "tiny"
        and summary.model_name == "candidate"
        and summary.metric == "accuracy"
    )

    assert isinstance(candidate_accuracy.summary, MetricSummary)
    assert candidate_accuracy.summary.count == 2
    assert candidate_accuracy.summary.std == 0.0


def test_paired_differences_join_models_by_same_seed():
    results = _evaluate()
    results += tuple(replace(result, experiment_seed=4) for result in results)

    comparisons = build_paired_comparisons(
        results,
        pairs=(("reference", "candidate"),),
        metrics=("accuracy",),
        bootstrap_seed=17,
        bootstrap_resamples=50,
    )

    assert len(comparisons) == 1
    assert comparisons[0].count == 2
    assert len(comparisons[0].paired_differences) == 2


def test_bootstrap_ci_is_deterministic_and_ordered():
    differences = np.array([-0.1, 0.0, 0.2, 0.3])

    first = bootstrap_confidence_interval(
        differences, random_state=23, resamples=200
    )
    second = bootstrap_confidence_interval(
        differences, random_state=23, resamples=200
    )

    assert first == second
    assert first[0] <= first[1]


def test_csv_round_trip_and_metadata_json_serialization(tmp_path):
    benchmark = run_repeated_benchmark(
        experiment_seeds=[0],
        bootstrap_resamples=20,
        model_specs=_tiny_specs(),
    )
    metadata = build_benchmark_metadata(
        benchmark,
        bootstrap_seed=42,
        bootstrap_resamples=20,
    )

    save_benchmark_results(benchmark, metadata, tmp_path, create_plots=False)

    with (tmp_path / "tables" / PER_RUN_METRICS_FILENAME).open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    with (tmp_path / "tables" / BENCHMARK_METADATA_FILENAME).open(
        encoding="utf-8"
    ) as handle:
        loaded_metadata = json.load(handle)

    assert rows
    assert tuple(rows[0]) == PER_RUN_COLUMNS
    assert loaded_metadata["experiment_seeds"] == [0]
    assert json.dumps(metadata, sort_keys=True)


def test_cli_smoke_creates_nonempty_machine_readable_artifacts(tmp_path):
    command = [
        sys.executable,
        "-m",
        "experiments.run_linear_benchmark",
        "--seeds",
        "2",
        "--output-dir",
        str(tmp_path),
        "--bootstrap-resamples",
        "100",
        "--no-plots",
    ]

    completed = subprocess.run(
        command,
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    for filename in (
        PER_RUN_METRICS_FILENAME,
        METRIC_SUMMARY_FILENAME,
        PAIRED_COMPARISONS_FILENAME,
        BENCHMARK_METADATA_FILENAME,
    ):
        path = tmp_path / "tables" / filename
        assert path.is_file()
        assert path.stat().st_size > 0
