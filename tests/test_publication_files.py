import csv
import json
from pathlib import Path

import tomllib


ROOT = Path(__file__).resolve().parents[1]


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
    path = ROOT / "notebooks" / "01_project_walkthrough.ipynb"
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
