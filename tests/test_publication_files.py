import csv
import json
from pathlib import Path

import numpy as np
import pytest
import tomllib

from linear_to_neural.evaluation import bootstrap_confidence_interval


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "01_project_walkthrough.ipynb"


REQUIRED_NOTEBOOK_SECTIONS = (
    "Цель проекта",
    "Устройство репозитория",
    "Воспроизводимость",
    "Основы двоичной классификации",
    "Логистическая регрессия с нуля",
    "Линейная hinge-модель и классический перцептрон",
    "Почему линейная модель не решает XOR и окружность",
    "Полиномиальные признаки",
    "NumPy MLP",
    "Прямой проход",
    "Функция потерь",
    "Обратное распространение ошибки",
    "Численная проверка градиентов",
    "Пример обучения NumPy MLP",
    "Проверка через PyTorch",
    "Реальный набор Breast Cancer Wisconsin",
    "Защита от утечки на реальных данных",
    "Порог 0.5, F1 и F2",
    "Итоговые результаты проекта",
    "Главные выводы",
    "Ограничения",
    "Как запустить проект",
)


def test_notebook_has_required_structure_and_no_forbidden_shortcuts():
    path = NOTEBOOK_PATH
    notebook = json.loads(path.read_text(encoding="utf-8"))
    markdown = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    code = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )

    assert all(section in markdown for section in REQUIRED_NOTEBOOK_SECTIONS)
    assert "От линейной модели к нейронной сети" in markdown
    assert "Проект не предназначен для клинической диагностики" in markdown
    assert "sys.path" not in code
    assert "PYTHONPATH" not in code
    assert "pip install" not in code
    assert "requests" not in code
    assert "fetch_openml" not in code
    assert "/" + "Users/" not in markdown + code
    assert "/" + "home/" not in markdown + code
    assert path.stat().st_size < 3_000_000


def test_notebook_is_sequentially_executed_without_saved_errors():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [
        cell for cell in notebook["cells"] if cell["cell_type"] == "code"
    ]

    assert [cell["execution_count"] for cell in code_cells] == list(
        range(1, len(code_cells) + 1)
    )
    assert all(
        output.get("output_type") != "error"
        for cell in code_cells
        for output in cell.get("outputs", [])
    )


def test_notebook_setup_owns_read_rows_and_final_section_executes():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [
        cell for cell in notebook["cells"] if cell["cell_type"] == "code"
    ]
    sources = ["".join(cell["source"]) for cell in code_cells]

    assert "def read_rows" in sources[0]
    assert sum("def read_rows" in source for source in sources) == 1

    namespace = {"__name__": "__notebook_test__"}
    exec(compile(sources[0], str(NOTEBOOK_PATH), "exec"), namespace)
    final_heading_index = next(
        index
        for index, cell in enumerate(notebook["cells"])
        if cell["cell_type"] == "markdown"
        and "## 19. Итоговые результаты проекта" in "".join(cell["source"])
    )
    for cell in notebook["cells"][final_heading_index + 1 :]:
        if cell["cell_type"] == "markdown":
            break
        exec(
            compile("".join(cell["source"]), str(NOTEBOOK_PATH), "exec"),
            namespace,
        )

    assert namespace["linear_selection"]
    assert namespace["feature_selection"]
    assert namespace["representation_selection"]
    assert namespace["compact_real"]


def test_notebook_parity_uses_numeric_condition_as_source_of_truth(tmp_path):
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    setup_source = "".join(notebook["cells"][1]["source"])
    parity_source = "".join(notebook["cells"][31]["source"])
    namespace = {"__name__": "__notebook_test__"}
    exec(compile(setup_source, str(NOTEBOOK_PATH), "exec"), namespace)
    exec(compile(parity_source, str(NOTEBOOK_PATH), "exec"), namespace)

    source_path = (
        ROOT
        / "reports"
        / "pytorch_parity"
        / "tables"
        / "exact_forward_parity.csv"
    )
    with source_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        fieldnames = list(rows[0])
    for index, row in enumerate(rows):
        numeric_passed = float(row["maximum_absolute_difference"]) <= float(
            row["tolerance"]
        )
        row["passed"] = str(numeric_passed).upper() if index % 2 else str(
            numeric_passed
        ).lower()
    copied_path = tmp_path / source_path.name
    with copied_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    namespace["parity_directory"] = tmp_path
    result = namespace["parity_file_result"](source_path.name)
    assert result["все строки пройдены"]

    rows[0]["passed"] = "false"
    with copied_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="не совпадает"):
        namespace["parity_file_result"](source_path.name)


def test_pyproject_declares_narrow_optional_tooling_groups():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = project["project"]["optional-dependencies"]

    assert project["project"]["name"] == "linear-to-neural"
    assert "нейрон" in project["project"]["description"].lower()
    assert "pytest-cov>=5" in extras["dev"]
    assert {item.split(">=")[0] for item in extras["notebook"]} >= {
        "jupyterlab", "nbconvert", "nbformat", "nbclient", "ipykernel"
    }
    assert {item.split(">=")[0] for item in extras["build"]} == {"build", "twine"}
    assert project["project"]["readme"] == "README.md"
    assert project["project"]["license"] == "MIT"
    assert project["project"]["license-files"] == ["LICENSE"]
    assert project["project"]["authors"] == [{"name": "Kirill Kopanev"}]
    assert project["project"]["urls"]["Repository"] == (
        "https://github.com/kopanevk/perceptron"
    )
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("MIT License\n")
    assert "Copyright (c) 2026 Kirill Kopanev" in license_text


def test_gitignore_and_ci_cover_generated_files_and_required_jobs():
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (
        "coverage.xml",
        ".ipynb_checkpoints/",
        "*.executed.ipynb",
        ".DS_Store",
        ".idea/",
    ):
        assert pattern in ignored

    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    for job in ("base-package:", "full-checks:", "build-package:", "notebook:"):
        assert job in workflow
    assert "push:" in workflow
    assert "pull_request:" in workflow
    assert "verify_repository.py --quick" in workflow
    assert "--import-mode=importlib" in workflow
    assert "nbconvert" in workflow
    assert "twine check" in workflow
    assert "--outer-repeats 3" not in workflow


def test_final_audit_files_have_stable_required_schemas():
    required = {
        "audit_findings.csv": {
            "id", "area", "severity", "path", "location", "observation",
            "evidence", "risk", "proposed_action", "status", "verification",
        },
        "audit_checks.csv": {
            "id", "area", "command", "exit_code", "status", "evidence",
        },
        "dependency_inventory.csv": {
            "group", "name", "specification", "purpose", "base_import_required",
        },
        "public_api_inventory.csv": {
            "module", "object", "kind", "exported", "requires_torch", "purpose",
        },
    }
    tables = ROOT / "reports" / "final_audit" / "tables"
    import csv

    for name, columns in required.items():
        with (tables / name).open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        assert set(reader.fieldnames or ()) == columns
        assert rows

    summary = json.loads(
        (ROOT / "reports" / "final_audit" / "audit_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["readiness"] in {"готов", "условно готов", "не готов"}


def _summary_value(path, **selection):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    row = next(
        current
        for current in rows
        if all(current.get(column) == str(value) for column, value in selection.items())
    )
    return f"{float(row['mean']):.4f} ± {float(row['std']):.4f}"


def test_readme_key_numbers_are_derived_from_saved_full_results():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    expected_values = []

    linear = ROOT / "reports" / "tables" / "metric_summary.csv"
    for dataset_name in ("gaussian_blobs", "xor", "circle"):
        expected_values.append(
            _summary_value(
                linear,
                dataset_name=dataset_name,
                model_name="custom_logistic",
                metric="balanced_accuracy",
            )
        )

    mapped = ROOT / "reports" / "feature_mapping" / "tables" / "metric_summary.csv"
    for dataset_name in ("xor", "circle"):
        expected_values.append(
            _summary_value(
                mapped,
                dataset_name=dataset_name,
                degree=2,
                model_name="custom_logistic",
                metric="balanced_accuracy",
            )
        )

    represented = (
        ROOT / "reports" / "representation_learning" / "tables" / "metric_summary.csv"
    )
    for dataset_name in ("xor", "circle", "moons"):
        for model_name in ("geometry_informed_logistic", "raw_numpy_mlp"):
            for metric in ("balanced_accuracy", "roc_auc"):
                expected_values.append(
                    _summary_value(
                        represented,
                        dataset_name=dataset_name,
                        model_name=model_name,
                        metric=metric,
                    )
                )

    real = (
        ROOT
        / "reports"
        / "real_breast_cancer"
        / "tables"
        / "probability_metric_summary.csv"
    )
    for model_name in (
        "prior_dummy",
        "custom_logistic",
        "sklearn_logistic",
        "numpy_mlp",
        "torch_mlp",
    ):
        for metric in ("roc_auc", "pr_auc", "log_loss", "brier_score"):
            expected_values.append(
                _summary_value(real, model=model_name, policy="", metric=metric)
            )

    assert all(value in readme for value in expected_values)


def test_saved_real_data_intervals_follow_recorded_seed_scheme():
    tables = ROOT / "reports" / "real_breast_cancer" / "tables"
    metadata = json.loads(
        (tables / "experiment_metadata.json").read_text(encoding="utf-8")
    )
    assert "bootstrap_seed" not in metadata
    scheme = metadata["paired_bootstrap_seed_scheme"]
    assert scheme == {
        "root_seed": 20_240_801,
        "probability_component_tag": 90,
        "threshold_component_tag": 91,
        "row_index": (
            "zero-based comparison_index in paired_comparisons.csv "
            "generation order"
        ),
        "derivation": (
            "np.random.SeedSequence([root_seed, component_tag, row_index])"
            ".generate_state(1, dtype=np.uint32)[0]"
        ),
    }

    with (tables / "paired_comparisons.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 132
    for row_index, row in enumerate(rows):
        differences = np.asarray(json.loads(row["paired_differences"]), dtype=float)
        component_tag = (
            scheme["probability_component_tag"]
            if row["scope"] == "probability"
            else scheme["threshold_component_tag"]
        )
        seed = int(
            np.random.SeedSequence(
                [scheme["root_seed"], component_tag, row_index]
            ).generate_state(1, dtype=np.uint32)[0]
        )
        actual_interval = bootstrap_confidence_interval(
            differences,
            random_state=seed,
            resamples=metadata["bootstrap_resamples"],
        )
        np.testing.assert_allclose(
            actual_interval,
            [float(row["ci_lower"]), float(row["ci_upper"])],
            rtol=0.0,
            atol=1e-15,
        )
        zero_count = int(np.count_nonzero(differences == 0.0))
        assert int(row["zero_difference_count"]) == zero_count
        assert float(row["zero_difference_share"]) == zero_count / len(differences)


def test_figure_provenance_covers_every_saved_png():
    csv_backed_patterns = (
        "figures/*.png",
        "feature_mapping/figures/balanced_accuracy_by_degree.png",
        "feature_mapping/figures/paired_improvement_degree_2_vs_raw.png",
        "representation_learning/figures/balanced_accuracy_by_model.png",
        "representation_learning/figures/pr_auc_by_model.png",
        "representation_learning/figures/roc_auc_by_model.png",
        "representation_learning/figures/paired_mlp_vs_raw_logistic.png",
        "pytorch_parity/figures/balanced_accuracy_numpy_vs_torch.png",
        "pytorch_parity/figures/log_loss_numpy_vs_torch.png",
        "pytorch_parity/figures/pr_auc_numpy_vs_torch.png",
        "pytorch_parity/figures/roc_auc_numpy_vs_torch.png",
        "pytorch_parity/figures/paired_balanced_accuracy_torch_minus_numpy.png",
        "real_breast_cancer/figures/*.png",
    )
    fitted_patterns = (
        "feature_mapping/figures/decision_boundaries_*.png",
        "representation_learning/figures/decision_boundary_*.png",
        "representation_learning/figures/hidden_unit_*.png",
        "representation_learning/figures/training_loss_*.png",
        "pytorch_parity/figures/decision_boundary_*.png",
        "pytorch_parity/figures/training_loss_*.png",
    )

    def matched(patterns):
        return {
            path
            for pattern in patterns
            for path in (ROOT / "reports").glob(pattern)
        }

    csv_backed = matched(csv_backed_patterns)
    requires_fit = matched(fitted_patterns)
    all_png = set((ROOT / "reports").rglob("*.png"))
    provenance = (ROOT / "reports" / "README.md").read_text(encoding="utf-8")

    assert len(csv_backed) == 38
    assert len(requires_fit) == 28
    assert csv_backed.isdisjoint(requires_fit)
    assert csv_backed | requires_fit == all_png
    for module_name in (
        "run_linear_benchmark",
        "compare_feature_mappings",
        "compare_manual_and_learned_representations",
        "compare_numpy_and_pytorch_mlp",
        "evaluate_real_breast_cancer",
    ):
        assert f"python -m experiments.{module_name}" in provenance
