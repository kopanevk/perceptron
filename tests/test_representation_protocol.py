import csv
import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from linear_to_neural.evaluation import BenchmarkModelSpec, ComponentSeeds
from linear_to_neural.feature_mapping import PolynomialFeatures2DFromScratch
from linear_to_neural.model_selection import stratified_train_test_split
from linear_to_neural.preprocessing import StandardScalerFromScratch
from linear_to_neural.representation_evaluation import (
    EXPERIMENT_METADATA_FILENAME,
    METRIC_SUMMARY_FILENAME,
    PAIRED_COMPARISONS_FILENAME,
    PER_RUN_COLUMNS,
    PER_RUN_METRICS_FILENAME,
    build_representation_metadata,
    evaluate_representations_on_split,
    run_representation_benchmark,
    save_representation_results,
)


class RecordingEstimator:
    fit_calls = []

    def __init__(self, name):
        self.name = name

    def fit(self, features, targets):
        type(self).fit_calls.append((self.name, np.array(features), np.array(targets)))
        return self

    def predict_proba(self, features):
        score = 1.0 / (1.0 + np.exp(-np.asarray(features)[:, 0]))
        return np.column_stack((1.0 - score, score))

    def predict(self, features):
        return (self.predict_proba(features)[:, 1] >= 0.5).astype(int)


class SpyMapper(PolynomialFeatures2DFromScratch):
    fit_calls = []

    def fit(self, features, targets=None):
        type(self).fit_calls.append((self.degree, np.array(features)))
        return super().fit(features, targets)


class SpyScaler(StandardScalerFromScratch):
    fit_calls = []

    def fit(self, features):
        type(self).fit_calls.append(np.array(features))
        return super().fit(features)


MODEL_NAMES = (
    "majority_dummy",
    "raw_logistic",
    "polynomial_degree_2_logistic",
    "polynomial_degree_3_logistic",
    "geometry_informed_logistic",
    "raw_numpy_mlp",
)


def _specs():
    return tuple(
        BenchmarkModelSpec(
            name=name,
            factory=lambda seed, name=name: RecordingEstimator(name),
            parameters={},
            has_probabilities=True,
        )
        for name in MODEL_NAMES
    )


def _split():
    features = np.column_stack((np.linspace(-2, 2, 40), np.arange(40)))
    targets = np.tile([0, 1], 20)
    return stratified_train_test_split(features, targets, test_size=0.25, random_state=7)


def _evaluate(split=None):
    return evaluate_representations_on_split(
        split=_split() if split is None else split,
        experiment_seed=3,
        dataset_name="xor",
        dataset_parameters={"n_samples": 40},
        component_seeds=ComponentSeeds(dataset=11, split=12, model=13),
        model_specs=_specs(),
        mapper_factory=SpyMapper,
        scaler_factory=SpyScaler,
    )


@pytest.fixture(autouse=True)
def _clear_spies():
    RecordingEstimator.fit_calls.clear()
    SpyMapper.fit_calls.clear()
    SpyScaler.fit_calls.clear()


def test_all_models_share_indices_and_raw_models_share_scaled_arrays():
    runs = _evaluate()
    assert len({run.train_indices for run in runs}) == 1
    assert len({run.test_indices for run in runs}) == 1
    fitted = {name: features for name, features, _ in RecordingEstimator.fit_calls}
    np.testing.assert_array_equal(fitted["raw_logistic"], fitted["raw_numpy_mlp"])


def test_mappers_and_separate_scalers_fit_only_on_outer_train():
    split = _split()
    _evaluate(split)
    assert [degree for degree, _ in SpyMapper.fit_calls] == [2, 3]
    for _, features in SpyMapper.fit_calls:
        np.testing.assert_array_equal(features, split.train_features)
    assert sorted(call.shape[1] for call in SpyScaler.fit_calls) == [2, 5, 9]


def test_test_changes_do_not_affect_preprocessing_model_fit_or_configuration():
    split = _split()
    changed = replace(
        split,
        test_features=np.full_like(split.test_features, 999_999.0),
        test_targets=1 - split.test_targets,
    )
    original = _evaluate(split)
    mapper_fit = tuple((degree, values.copy()) for degree, values in SpyMapper.fit_calls)
    scaler_fit = tuple(values.copy() for values in SpyScaler.fit_calls)
    changed_runs = _evaluate(changed)

    for before, after in zip(mapper_fit, SpyMapper.fit_calls[-2:]):
        assert before[0] == after[0]
        np.testing.assert_array_equal(before[1], after[1])
    for before, after in zip(scaler_fit, SpyScaler.fit_calls[-3:]):
        np.testing.assert_array_equal(before, after)
    assert [run.model_parameters for run in original] == [
        run.model_parameters for run in changed_runs
    ]
    assert all(
        not np.any(features == 999_999.0)
        for _, features, _ in RecordingEstimator.fit_calls
    )


def test_repeated_protocol_is_seeded_and_does_not_change_global_rng():
    state = np.random.get_state()
    before = (state[0], state[1].copy(), state[2], state[3], state[4])
    first = run_representation_benchmark(
        experiment_seeds=[0], bootstrap_resamples=20, model_specs=_specs()
    )
    second = run_representation_benchmark(
        experiment_seeds=[0], bootstrap_resamples=20, model_specs=_specs()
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


def test_rows_artifacts_and_metadata_are_stable(tmp_path):
    benchmark = run_representation_benchmark(
        experiment_seeds=[0], bootstrap_resamples=20, model_specs=_specs()
    )
    assert tuple(benchmark.runs[0].to_row()) == PER_RUN_COLUMNS
    metadata = build_representation_metadata(
        benchmark, bootstrap_seed=42, bootstrap_resamples=20
    )
    save_representation_results(benchmark, metadata, tmp_path, create_plots=False)

    with (tmp_path / "tables" / PER_RUN_METRICS_FILENAME).open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    with (tmp_path / "tables" / EXPERIMENT_METADATA_FILENAME).open() as handle:
        loaded = json.load(handle)
    assert rows
    assert tuple(rows[0]) == PER_RUN_COLUMNS
    assert loaded["experiment_seeds"] == [0]
    assert json.dumps(metadata, sort_keys=True)


def test_cli_smoke_creates_machine_readable_artifacts(tmp_path):
    command = [
        sys.executable,
        "-m",
        "experiments.compare_manual_and_learned_representations",
        "--seeds",
        "2",
        "--output-dir",
        str(tmp_path),
        "--bootstrap-resamples",
        "100",
        "--hidden-units",
        "4",
        "--max-epochs",
        "20",
        "--batch-size",
        "8",
        "--activation",
        "tanh",
        "--no-plots",
    ]
    completed = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, check=False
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
