import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from linear_to_neural.torch_evaluation import (
    EXACT_GRADIENT_FILENAME,
    EXACT_FORWARD_FILENAME,
    EXACT_LOSS_FILENAME,
    EXACT_UPDATE_FILENAME,
    default_torch_parity_model_specs,
    run_torch_parity_benchmark,
)


def test_model_roster_and_framework_labels_are_fixed():
    specs = default_torch_parity_model_specs(
        {"hidden_units": 4, "max_epochs": 2, "batch_size": None}
    )
    assert [spec.name for spec in specs] == [
        "majority_dummy",
        "raw_logistic",
        "geometry_informed_logistic",
        "raw_numpy_mlp",
        "raw_torch_mlp",
    ]
    assert [spec.framework for spec in specs] == [
        "baseline",
        "numpy",
        "numpy",
        "numpy",
        "torch",
    ]


def test_repeated_protocol_has_paired_splits_shared_raw_arrays_and_parameters():
    benchmark = run_torch_parity_benchmark(
        experiment_seeds=(0,),
        bootstrap_resamples=20,
        mlp_configuration={"hidden_units": 4, "max_epochs": 2, "batch_size": None},
    )
    assert len(benchmark.runs) == 20
    for dataset in {run.dataset_name for run in benchmark.runs}:
        selected = [run for run in benchmark.runs if run.dataset_name == dataset]
        assert len({(run.train_indices, run.test_indices) for run in selected}) == 1
        mlps = [run for run in selected if run.model_name in {"raw_numpy_mlp", "raw_torch_mlp"}]
        assert len(mlps) == 2
        assert all(run.feature_degree == 1 for run in mlps)
        assert all(run.feature_names == ("x1", "x2") for run in mlps)
        assert mlps[0].initialization_fingerprint == mlps[1].initialization_fingerprint
        assert mlps[0].learned_parameter_count == mlps[1].learned_parameter_count == 17
    assert len(benchmark.paired_comparisons) == 64


def test_benchmark_preserves_global_numpy_and_torch_rng():
    np.random.seed(701)
    expected_numpy = np.random.random(6)
    np.random.seed(701)
    torch.manual_seed(702)
    expected_torch = torch.rand(6)
    torch.manual_seed(702)

    run_torch_parity_benchmark(
        experiment_seeds=(0,),
        bootstrap_resamples=20,
        mlp_configuration={"hidden_units": 4, "max_epochs": 1, "batch_size": None},
    )

    np.testing.assert_array_equal(np.random.random(6), expected_numpy)
    torch.testing.assert_close(torch.rand(6), expected_torch, rtol=0.0, atol=0.0)


def test_cli_smoke_creates_exact_and_repeated_artifacts(tmp_path):
    output = tmp_path / "torch-parity"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.compare_numpy_and_pytorch_mlp",
            "--seeds",
            "2",
            "--output-dir",
            str(output),
            "--bootstrap-resamples",
            "100",
            "--hidden-units",
            "8",
            "--max-epochs",
            "30",
            "--batch-size",
            "32",
            "--activation",
            "tanh",
            "--no-plots",
        ],
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    tables = output / "tables"
    required = [
        EXACT_FORWARD_FILENAME,
        EXACT_LOSS_FILENAME,
        EXACT_GRADIENT_FILENAME,
        EXACT_UPDATE_FILENAME,
        "per_run_metrics.csv",
        "metric_summary.csv",
        "paired_comparisons.csv",
        "experiment_metadata.json",
    ]
    for name in required:
        assert (tables / name).stat().st_size > 0

    with (tables / EXACT_GRADIENT_FILENAME).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        assert len(rows) == 16
        assert all(row["passed"] == "true" for row in rows)
    metadata = json.loads((tables / "experiment_metadata.json").read_text())
    assert metadata["device"] == "cpu"
    assert metadata["dtype"] == "float64"
    assert "torch_version" in metadata
