import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from linear_to_neural.real_data_evaluation import (
    MODEL_NAMES,
    REQUIRED_TABLE_FILENAMES,
    run_real_data_evaluation,
)


def _small_result():
    return run_real_data_evaluation(
        outer_splits=3,
        outer_repeats=1,
        inner_splits=2,
        bootstrap_resamples=20,
        mlp_configuration={"hidden_units": 4, "max_epochs": 2, "batch_size": None},
        logistic_configuration={"epochs": 2, "batch_size": 32},
    )


def test_nested_protocol_pairing_oof_coverage_and_initialization():
    result = _small_result()
    assert {row.model_name for row in result.probability_metrics} == set(MODEL_NAMES)
    assert len(result.probability_metrics) == 3 * 5
    assert len(result.threshold_metrics) == 3 * 5 * 3
    assert len(result.selected_thresholds) == 3 * 5 * 2

    for repeat in range(1):
        for sample_index in range(569):
            selected = [
                row
                for row in result.outer_predictions
                if row.outer_repeat == repeat and row.original_sample_index == sample_index
            ]
            assert len(selected) == 5
            assert {row.model_name for row in selected} == set(MODEL_NAMES)

    keys = [
        (row.outer_repeat, row.outer_fold, row.original_sample_index, row.model_name)
        for row in result.outer_predictions
    ]
    assert len(keys) == len(set(keys))
    for audit in result.protocol_audit:
        assert set(audit.fit_indices).isdisjoint(audit.validation_indices)
        assert audit.scaler_fit_indices == audit.fit_indices
        assert audit.oof_complete
        if audit.stage == "outer":
            assert set(audit.fit_indices).isdisjoint(audit.test_indices)
    for repeat in range(1):
        for fold in range(3):
            selected = [
                row for row in result.outer_predictions
                if row.outer_repeat == repeat and row.outer_fold == fold
                and row.model_name in {"numpy_mlp", "torch_mlp"}
            ]
            assert len({row.initialization_fingerprint for row in selected}) == 1


def test_protocol_is_reproducible_json_serializable_and_preserves_global_rng():
    np.random.seed(803)
    expected_numpy = np.random.random(6)
    np.random.seed(803)
    torch.manual_seed(804)
    expected_torch = torch.rand(6)
    torch.manual_seed(804)

    first = _small_result()
    second = _small_result()

    assert [row.to_row() for row in first.selected_thresholds] == [
        row.to_row() for row in second.selected_thresholds
    ]
    first_probabilities = [row.probability_malignant for row in first.outer_predictions]
    second_probabilities = [row.probability_malignant for row in second.outer_predictions]
    np.testing.assert_array_equal(first_probabilities, second_probabilities)
    json.dumps(first.metadata)
    assert first.metadata["sample_count"] == first.dataset_summary["sample_count"]
    assert first.metadata["feature_count"] == first.dataset_summary["feature_count"]
    assert first.metadata["class_counts"] == {
        "benign_0": first.dataset_summary["negative_benign_count"],
        "malignant_1": first.dataset_summary["positive_malignant_count"],
    }
    assert "bootstrap_seed" not in first.metadata
    for comparison in first.paired_comparisons:
        differences = np.asarray(comparison.paired_differences)
        zero_count = int(np.count_nonzero(differences == 0.0))
        assert comparison.zero_difference_count == zero_count
        assert comparison.zero_difference_share == zero_count / len(differences)
    assert all(
        np.isfinite(value)
        for row in first.probability_metrics
        for value in (row.roc_auc, row.pr_auc, row.log_loss, row.brier_score)
    )
    np.testing.assert_array_equal(np.random.random(6), expected_numpy)
    torch.testing.assert_close(torch.rand(6), expected_torch, rtol=0.0, atol=0.0)


def test_cli_smoke_creates_stable_nonempty_artifacts(tmp_path):
    output = tmp_path / "real"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.evaluate_real_breast_cancer",
            "--outer-splits", "3",
            "--outer-repeats", "1",
            "--inner-splits", "2",
            "--output-dir", str(output),
            "--bootstrap-resamples", "100",
            "--hidden-units", "8",
            "--max-epochs", "30",
            "--batch-size", "32",
            "--activation", "tanh",
            "--no-plots",
        ],
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    for filename in REQUIRED_TABLE_FILENAMES:
        assert (output / "tables" / filename).stat().st_size > 0
    with (output / "tables" / "outer_predictions.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert {row["model"] for row in rows} == set(MODEL_NAMES)
    assert all(row["target"] in {"0", "1"} for row in rows)
    metadata = json.loads((output / "tables" / "experiment_metadata.json").read_text())
    assert metadata["positive_class"] == "malignant"
    assert metadata["project_target_mapping"] == {"0": "benign", "1": "malignant"}
