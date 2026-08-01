import csv
import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from linear_to_neural.evaluation import BenchmarkModelSpec, ComponentSeeds
from linear_to_neural.feature_mapping import PolynomialFeatures2DFromScratch
from linear_to_neural.feature_mapping_evaluation import (
    EXPERIMENT_METADATA_FILENAME,
    FEATURE_MAPPING_PER_RUN_COLUMNS,
    METRIC_SUMMARY_FILENAME,
    PAIRED_COMPARISONS_FILENAME,
    PER_RUN_METRICS_FILENAME,
    build_feature_mapping_metadata,
    build_feature_mapping_paired_comparisons,
    evaluate_feature_mapping_combinations,
    run_feature_mapping_benchmark,
    save_feature_mapping_results,
)
from linear_to_neural.model_selection import stratified_train_test_split
from linear_to_neural.preprocessing import StandardScalerFromScratch


class RecordingEstimator:
    fit_calls = []

    def __init__(self, offset=0.0):
        self.offset = offset

    def fit(self, features, targets):
        type(self).fit_calls.append((np.array(features), np.array(targets)))
        return self

    def decision_function(self, features):
        return np.asarray(features)[:, 0] + self.offset

    def predict(self, features):
        return (self.decision_function(features) >= 0).astype(int)


class SpyMapper(PolynomialFeatures2DFromScratch):
    fit_calls = []

    def fit(self, features, targets=None):
        type(self).fit_calls.append(np.array(features, copy=True))
        return super().fit(features, targets)


class SpyScaler(StandardScalerFromScratch):
    fit_calls = []

    def fit(self, features):
        type(self).fit_calls.append(np.array(features, copy=True))
        return super().fit(features)


def _specs():
    return (
        BenchmarkModelSpec(
            name="candidate",
            factory=lambda seed: RecordingEstimator(0.0),
            parameters={"offset": 0.0},
            has_decision_function=True,
        ),
        BenchmarkModelSpec(
            name="reference",
            factory=lambda seed: RecordingEstimator(0.2),
            parameters={"offset": 0.2},
            has_decision_function=True,
        ),
    )


def _split():
    features = np.column_stack((np.linspace(-2, 2, 40), np.arange(40)))
    targets = np.tile([0, 1], 20)
    return stratified_train_test_split(features, targets, test_size=0.25, random_state=7)


def _evaluate(split=None, degrees=(1, 2)):
    return evaluate_feature_mapping_combinations(
        split=_split() if split is None else split,
        experiment_seed=3,
        dataset_name="tiny",
        dataset_parameters={"n_samples": 40},
        component_seeds=ComponentSeeds(dataset=11, split=12, model=13),
        degrees=degrees,
        model_specs=_specs(),
        mapper_factory=SpyMapper,
        scaler_factory=SpyScaler,
    )


@pytest.fixture(autouse=True)
def _clear_spies():
    RecordingEstimator.fit_calls.clear()
    SpyMapper.fit_calls.clear()
    SpyScaler.fit_calls.clear()


def test_all_degree_model_combinations_share_split_indices():
    runs = _evaluate()
    assert len({run.train_indices for run in runs}) == 1
    assert len({run.test_indices for run in runs}) == 1


def test_mapper_and_scaler_are_fit_once_per_degree_on_train_only():
    split = _split()
    _evaluate(split)

    assert len(SpyMapper.fit_calls) == 2
    assert len(SpyScaler.fit_calls) == 2
    for mapper_input in SpyMapper.fit_calls:
        np.testing.assert_array_equal(mapper_input, split.train_features)
    assert SpyScaler.fit_calls[0].shape[1] == 2
    assert SpyScaler.fit_calls[1].shape[1] == 5


def test_test_data_does_not_participate_in_mapper_scaler_or_model_fit():
    split = _split()
    changed = replace(
        split,
        test_features=np.full_like(split.test_features, 999_999.0),
        test_targets=1 - split.test_targets,
    )

    original = _evaluate(split)
    original_mapper = tuple(call.copy() for call in SpyMapper.fit_calls)
    original_scaler = tuple(call.copy() for call in SpyScaler.fit_calls)
    changed_runs = _evaluate(changed)

    for before, after in zip(original_mapper, SpyMapper.fit_calls[-2:]):
        np.testing.assert_array_equal(before, after)
    for before, after in zip(original_scaler, SpyScaler.fit_calls[-2:]):
        np.testing.assert_array_equal(before, after)
    assert [run.model_parameters for run in original] == [
        run.model_parameters for run in changed_runs
    ]
    assert all(
        not np.any(features == 999_999.0)
        for features, _ in RecordingEstimator.fit_calls
    )


def test_same_seed_is_reproducible_and_global_rng_is_unchanged():
    state = np.random.get_state()
    before = (state[0], state[1].copy(), state[2], state[3], state[4])
    first = run_feature_mapping_benchmark(
        experiment_seeds=[4],
        degrees=[1],
        bootstrap_resamples=20,
        model_specs=_specs(),
    )
    second = run_feature_mapping_benchmark(
        experiment_seeds=[4],
        degrees=[1],
        bootstrap_resamples=20,
        model_specs=_specs(),
    )
    after = np.random.get_state()

    signature = lambda result: tuple(
        (run.dataset_name, run.test_indices, run.model_name, run.metrics)
        for run in result.runs
    )
    assert signature(first) == signature(second)
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_paired_differences_join_same_dataset_seed_and_model():
    runs = _evaluate()
    runs += tuple(replace(run, experiment_seed=4) for run in runs)

    comparisons = build_feature_mapping_paired_comparisons(
        runs,
        degree_pairs=((1, 2),),
        model_pairs=(("reference", "candidate"),),
        metrics=("balanced_accuracy",),
        bootstrap_seed=17,
        bootstrap_resamples=50,
    )

    degree_comparison = next(c for c in comparisons if c.comparison_type == "degree")
    assert degree_comparison.count == 2
    assert degree_comparison.model_name == "candidate"
    assert len(degree_comparison.paired_differences) == 2


def test_rows_csv_and_metadata_have_stable_serializable_schema(tmp_path):
    benchmark = run_feature_mapping_benchmark(
        experiment_seeds=[0],
        degrees=[1, 2],
        bootstrap_resamples=20,
        model_specs=_specs(),
    )
    assert tuple(benchmark.runs[0].to_row()) == FEATURE_MAPPING_PER_RUN_COLUMNS
    metadata = build_feature_mapping_metadata(
        benchmark, bootstrap_seed=42, bootstrap_resamples=20
    )
    save_feature_mapping_results(benchmark, metadata, tmp_path, create_plots=False)

    with (tmp_path / "tables" / PER_RUN_METRICS_FILENAME).open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    with (tmp_path / "tables" / EXPERIMENT_METADATA_FILENAME).open(
        encoding="utf-8"
    ) as handle:
        loaded = json.load(handle)

    assert rows
    assert tuple(rows[0]) == FEATURE_MAPPING_PER_RUN_COLUMNS
    assert loaded["degrees"] == [1, 2]
    assert json.dumps(metadata, sort_keys=True)


def test_cli_smoke_creates_required_artifacts(tmp_path):
    command = [
        sys.executable,
        "-m",
        "experiments.compare_feature_mappings",
        "--seeds",
        "2",
        "--degrees",
        "1",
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
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    for filename in (
        PER_RUN_METRICS_FILENAME,
        METRIC_SUMMARY_FILENAME,
        PAIRED_COMPARISONS_FILENAME,
        EXPERIMENT_METADATA_FILENAME,
    ):
        path = tmp_path / "tables" / filename
        assert path.is_file()
        assert path.stat().st_size > 0

    with (tmp_path / "tables" / METRIC_SUMMARY_FILENAME).open(
        newline="", encoding="utf-8"
    ) as handle:
        summaries = list(csv.DictReader(handle))
    lookup = {
        (row["dataset_name"], int(row["degree"]), row["model_name"], row["metric"]): float(row["mean"])
        for row in summaries
    }
    assert lookup[("gaussian_blobs", 1, "custom_logistic", "balanced_accuracy")] > 0.9
    for dataset_name in ("xor", "circle"):
        raw = lookup[(dataset_name, 1, "custom_logistic", "balanced_accuracy")]
        mapped = lookup[(dataset_name, 2, "custom_logistic", "balanced_accuracy")]
        assert mapped - raw > 0.3
