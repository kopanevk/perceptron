import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from linear_to_neural import evaluation
from linear_to_neural import feature_mapping_evaluation
from linear_to_neural import representation_evaluation
from tools.check_russian_documentation import (
    analyze_markdown_text,
    analyze_notebook,
    collect_documentation_findings,
)
from tools.verify_repository import find_absolute_home_paths, validate_saved_reports


def test_russian_documentation_checker_reports_plain_prose_and_locations(tmp_path):
    findings = analyze_markdown_text(
        "Обычная строка содержит dataset и metrics.\n",
        source=tmp_path / "example.md",
    )

    assert [(item.location, item.word) for item in findings] == [
        ("строка 1", "dataset"),
        ("строка 1", "metrics"),
    ]


def test_russian_documentation_checker_ignores_technical_context(tmp_path):
    text = """Техническое имя `dataset_summary.csv` допустимо.

```bash
python -m experiments.run_linear_benchmark --help
```

Ссылка https://example.test/metrics не является русской прозой.
Файл test_dataset.py тоже допустим.
"""

    assert analyze_markdown_text(text, source=tmp_path / "example.md") == []


def test_russian_documentation_checker_reads_only_notebook_markdown(tmp_path):
    notebook = {
        "cells": [
            {"cell_type": "code", "source": ["dataset = 1\n"]},
            {"cell_type": "markdown", "source": ["Плохое слово: pipeline.\n"]},
        ]
    }
    path = tmp_path / "example.ipynb"
    path.write_text(json.dumps(notebook), encoding="utf-8")

    findings = analyze_notebook(path)

    assert [(item.location, item.word) for item in findings] == [
        ("ячейка 2, строка 1", "pipeline")
    ]


@pytest.mark.parametrize(
    ("module", "builder", "benchmark"),
    [
        (
            evaluation,
            evaluation.build_benchmark_metadata,
            SimpleNamespace(
                experiment_seeds=(0,), dataset_parameters={}, model_configurations={}
            ),
        ),
        (
            feature_mapping_evaluation,
            feature_mapping_evaluation.build_feature_mapping_metadata,
            SimpleNamespace(
                experiment_seeds=(0,),
                degrees=(1,),
                feature_names_by_degree={"1": ["x1", "x2"]},
                dataset_parameters={},
                model_configurations={},
            ),
        ),
        (
            representation_evaluation,
            representation_evaluation.build_representation_metadata,
            SimpleNamespace(
                experiment_seeds=(0,),
                dataset_parameters={},
                model_configurations={},
                mlp_configuration={"hidden_units": 2, "activation": "tanh"},
            ),
        ),
    ],
)
def test_metadata_records_portable_python_command(monkeypatch, module, builder, benchmark):
    nonportable = "/" + "Users/example/.venv/bin/python"
    monkeypatch.setattr(module.sys, "executable", nonportable)

    metadata = builder(benchmark, bootstrap_seed=1, bootstrap_resamples=10)

    assert metadata["command_python"] == "python"


def test_saved_reports_are_portable_and_match_declared_protocols(tmp_path):
    root = Path(__file__).resolve().parents[1]

    summary = validate_saved_reports(root)

    assert summary["report_sets"] == 5
    assert summary["csv_files"] == 27
    assert summary["json_files"] == 5
    assert summary["png_files"] == 66
    assert find_absolute_home_paths(root) == []

    unix_macos = "/" + "Users/example/project"
    unix_linux = "/" + "home/example/project"
    windows = "C:" + "\\" + "Users" + "\\" + "example"
    (tmp_path / "README.md").write_text(
        f"{unix_macos}\n{unix_linux}\n{windows}\n", encoding="utf-8"
    )
    assert find_absolute_home_paths(tmp_path) == [
        "README.md:1",
        "README.md:2",
        "README.md:3",
    ]


def test_repository_documentation_passes_russian_prose_check():
    root = Path(__file__).resolve().parents[1]
    assert collect_documentation_findings(root) == []


def test_repository_verifier_script_starts_without_pythonpath_override():
    root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)

    completed = subprocess.run(
        [sys.executable, "tools/verify_repository.py", "--help"],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "--quick" in completed.stdout
    assert "--full" in completed.stdout
