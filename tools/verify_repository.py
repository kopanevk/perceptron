"""Воспроизводимая быстрая и полная проверка репозитория."""

from __future__ import annotations

import argparse
import compileall
import csv
import inspect
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

if __package__:
    from .check_russian_documentation import collect_documentation_findings
else:
    from check_russian_documentation import collect_documentation_findings


@dataclass(frozen=True)
class ReportSpecification:
    name: str
    directory: str
    metadata: str
    tables: tuple[tuple[str, int], ...]
    principal_table: str
    key_columns: tuple[str, ...]
    figure_count: int


REPORT_SPECS = (
    ReportSpecification(
        "линейные модели",
        "reports",
        "tables/benchmark_metadata.json",
        (("per_run_metrics.csv", 360), ("metric_summary.csv", 135), ("paired_comparisons.csv", 75)),
        "per_run_metrics.csv",
        ("experiment_seed", "dataset_name", "model_name"),
        4,
    ),
    ReportSpecification(
        "полиномиальные признаки",
        "reports/feature_mapping",
        "tables/experiment_metadata.json",
        (("per_run_metrics.csv", 1440), ("metric_summary.csv", 540), ("paired_comparisons.csv", 288)),
        "per_run_metrics.csv",
        ("experiment_seed", "dataset_name", "degree", "model_name"),
        5,
    ),
    ReportSpecification(
        "обучение представлений",
        "reports/representation_learning",
        "tables/experiment_metadata.json",
        (("per_run_metrics.csv", 480), ("metric_summary.csv", 192), ("paired_comparisons.csv", 96)),
        "per_run_metrics.csv",
        ("experiment_seed", "dataset_name", "model_name"),
        21,
    ),
    ReportSpecification(
        "соответствие NumPy и PyTorch",
        "reports/pytorch_parity",
        "tables/experiment_metadata.json",
        (
            ("exact_forward_parity.csv", 10),
            ("exact_gradient_parity.csv", 16),
            ("exact_loss_parity.csv", 5),
            ("exact_update_parity.csv", 22),
            ("per_run_metrics.csv", 400),
            ("metric_summary.csv", 160),
            ("paired_comparisons.csv", 64),
        ),
        "per_run_metrics.csv",
        ("experiment_seed", "dataset_name", "model_name"),
        13,
    ),
    ReportSpecification(
        "реальные данные",
        "reports/real_breast_cancer",
        "tables/experiment_metadata.json",
        (
            ("dataset_summary.csv", 1),
            ("feature_summary.csv", 30),
            ("outer_predictions.csv", 8535),
            ("per_fold_probability_metrics.csv", 75),
            ("per_fold_threshold_metrics.csv", 225),
            ("probability_metric_summary.csv", 20),
            ("threshold_metric_summary.csv", 120),
            ("selected_thresholds.csv", 150),
            ("paired_comparisons.csv", 132),
            ("logistic_coefficients.csv", 900),
            ("logistic_coefficient_stability.csv", 60),
        ),
        "outer_predictions.csv",
        ("outer_repeat", "outer_fold", "original_sample_index", "model"),
        23,
    ),
)

_HOME_PREFIXES = ("/" + "Users/", "/" + "home/", "C:" + "\\\\")
_TEXT_SUFFIXES = {".md", ".py", ".json", ".csv", ".toml", ".yml", ".yaml", ".ipynb", ".txt"}


def _iter_repository_text_files(root: Path) -> Iterable[Path]:
    names = ("README.md", "AUDIT.md", "CONTRIBUTING.md", "pyproject.toml")
    for name in names:
        path = root / name
        if path.is_file():
            yield path
    for directory_name in (
        "src", "experiments", "tests", "reports", "notebooks", "tools", "docs", ".github"
    ):
        directory = root / directory_name
        if not directory.is_dir():
            continue
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix.lower() in _TEXT_SUFFIXES:
                yield path


def find_absolute_home_paths(root: Path) -> list[str]:
    matches: list[str] = []
    for path in _iter_repository_text_files(root):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        for line_number, line in enumerate(lines, start=1):
            if any(prefix in line for prefix in _HOME_PREFIXES):
                matches.append(f"{path.relative_to(root)}:{line_number}")
    return sorted(matches)


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"отсутствует или пуст файл {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not reader.fieldnames:
        raise ValueError(f"в {path} отсутствует заголовок")
    for row_number, row in enumerate(rows, start=2):
        for column, value in row.items():
            if value is None:
                raise ValueError(f"нарушена схема {path}:{row_number}:{column}")
            if value.strip().lower() in {"nan", "inf", "+inf", "-inf"}:
                raise ValueError(f"недопустимое значение {path}:{row_number}:{column}")
    return list(reader.fieldnames), rows


def _validate_full_metadata(specification: ReportSpecification, metadata: dict) -> None:
    if specification.directory == "reports":
        if metadata.get("seed_count") != 20 or metadata.get("bootstrap_resamples") != 10_000:
            raise ValueError("основной полный отчёт заменён сокращённым запуском")
    elif specification.directory == "reports/feature_mapping":
        if metadata.get("seed_count") != 20 or metadata.get("degrees") != [1, 2, 3]:
            raise ValueError("отчёт полиномиальных признаков не соответствует полному запуску")
    elif specification.directory == "reports/representation_learning":
        configuration = metadata.get("model_configurations", {}).get("raw_numpy_mlp", {})
        if metadata.get("seed_count") != 20 or configuration.get("max_epochs") != 2000:
            raise ValueError("отчёт NumPy MLP не соответствует полному запуску")
    elif specification.directory == "reports/pytorch_parity":
        configuration = metadata.get("model_configurations", {}).get("raw_torch_mlp", {})
        if len(metadata.get("experiment_seeds", [])) != 20 or configuration.get("max_epochs") != 2000:
            raise ValueError("отчёт PyTorch не соответствует полному запуску")
    elif specification.directory == "reports/real_breast_cancer":
        outer = metadata.get("outer_cv", {})
        inner = metadata.get("inner_cv", {})
        configuration = metadata.get("model_configurations", {}).get("numpy_mlp", {})
        if (
            outer.get("splits") != 5
            or outer.get("repeats") != 3
            or inner.get("splits") != 3
            or configuration.get("max_epochs") != 1000
            or metadata.get("bootstrap_resamples") != 10_000
        ):
            raise ValueError("отчёт реальных данных не соответствует полному запуску")


def validate_saved_reports(root: Path) -> dict[str, int]:
    csv_count = 0
    json_count = 0
    png_count = 0
    for specification in REPORT_SPECS:
        directory = root / specification.directory
        tables = directory / "tables"
        metadata_path = directory / specification.metadata
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        _validate_full_metadata(specification, metadata)
        json_count += 1
        principal_rows: list[dict[str, str]] | None = None
        for filename, expected_count in specification.tables:
            _, rows = _read_csv(tables / filename)
            if len(rows) != expected_count:
                raise ValueError(
                    f"{tables / filename}: ожидалось {expected_count} строк, получено {len(rows)}"
                )
            if filename == specification.principal_table:
                principal_rows = rows
            csv_count += 1
        if principal_rows is None:
            raise ValueError(f"не найдена основная таблица {specification.name}")
        keys = [tuple(row[column] for column in specification.key_columns) for row in principal_rows]
        if len(keys) != len(set(keys)):
            raise ValueError(f"повторяющиеся ключи в отчёте: {specification.name}")
        figures = sorted((directory / "figures").glob("*.png"))
        if len(figures) != specification.figure_count:
            raise ValueError(f"неверное число рисунков: {specification.name}")
        for figure in figures:
            data = figure.read_bytes()
            if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"повреждён PNG: {figure}")
        png_count += len(figures)
    return {
        "report_sets": len(REPORT_SPECS),
        "csv_files": csv_count,
        "json_files": json_count,
        "png_files": png_count,
    }


def _repository_root() -> Path:
    current = Path(__file__).resolve()
    for candidate in current.parents:
        if (candidate / "pyproject.toml").is_file() and (candidate / "src").is_dir():
            return candidate
    raise RuntimeError("не найден корень репозитория")


def _check_imports(root: Path) -> None:
    import linear_to_neural
    from linear_to_neural.models import LogisticRegressionFromScratch

    source = (root / "src").resolve()
    paths = (Path(inspect.getfile(linear_to_neural)).resolve(), Path(inspect.getfile(LogisticRegressionFromScratch)).resolve())
    if not all(source in path.parents for path in paths):
        raise RuntimeError("импорт выполнен не из текущего src")
    if "torch" in sys.modules:
        raise RuntimeError("базовый импорт преждевременно загрузил PyTorch")


def _check_empty_files(root: Path) -> None:
    empty: list[str] = []
    for name in ("src", "experiments", "tests", "notebooks", "tools"):
        directory = root / name
        if directory.is_dir():
            empty.extend(str(path.relative_to(root)) for path in directory.rglob("*") if path.is_file() and path.stat().st_size == 0)
    if empty:
        raise RuntimeError("пустые файлы: " + ", ".join(sorted(empty)))


def _quick_experiment_commands(output_root: Path) -> tuple[tuple[str, ...], ...]:
    common = ("--bootstrap-resamples", "20", "--no-plots")
    return (
        ("-m", "experiments.run_linear_benchmark", "--seeds", "1", "--output-dir", str(output_root / "linear"), *common),
        ("-m", "experiments.compare_feature_mappings", "--seeds", "1", "--degrees", "1", "2", "3", "--output-dir", str(output_root / "features"), *common),
        ("-m", "experiments.compare_manual_and_learned_representations", "--seeds", "1", "--output-dir", str(output_root / "numpy"), "--hidden-units", "4", "--max-epochs", "2", "--batch-size", "32", "--activation", "tanh", *common),
        ("-m", "experiments.compare_numpy_and_pytorch_mlp", "--seeds", "1", "--output-dir", str(output_root / "torch"), "--hidden-units", "4", "--max-epochs", "2", "--batch-size", "32", "--activation", "tanh", *common),
        ("-m", "experiments.evaluate_real_breast_cancer", "--outer-splits", "3", "--outer-repeats", "1", "--inner-splits", "2", "--output-dir", str(output_root / "real"), "--hidden-units", "4", "--max-epochs", "2", "--batch-size", "32", "--activation", "tanh", *common),
    )


def _run(command: tuple[str, ...], *, root: Path, environment: dict[str, str]) -> None:
    completed = subprocess.run(
        [sys.executable, *command],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"команда завершилась с кодом {completed.returncode}: {' '.join(command)}\n"
            f"{completed.stdout}\n{completed.stderr}"
        )


def run_quick_verification(root: Path) -> dict[str, object]:
    started = time.perf_counter()
    _check_imports(root)
    _check_empty_files(root)
    absolute_paths = find_absolute_home_paths(root)
    if absolute_paths:
        raise RuntimeError("найдены абсолютные домашние пути: " + ", ".join(absolute_paths))
    language_findings = collect_documentation_findings(root)
    if language_findings:
        raise RuntimeError(f"не пройдена языковая проверка: {language_findings[0]}")
    reports = validate_saved_reports(root)
    for directory in ("src", "experiments", "tests", "tools"):
        if not compileall.compile_dir(root / directory, quiet=1):
            raise RuntimeError(f"ошибка compileall: {directory}")
    with tempfile.TemporaryDirectory(prefix="linear-to-neural-quick-") as temporary:
        temporary_path = Path(temporary)
        environment = os.environ.copy()
        environment["MPLBACKEND"] = "Agg"
        environment["MPLCONFIGDIR"] = str(temporary_path / "matplotlib")
        for command in _quick_experiment_commands(temporary_path):
            _run(command, root=root, environment=environment)
    return {
        "mode": "quick",
        "report_summary": reports,
        "experiment_commands": 5,
        "duration_seconds": time.perf_counter() - started,
    }


def run_full_verification(root: Path) -> dict[str, object]:
    result = run_quick_verification(root)
    environment = os.environ.copy()
    environment["MPLBACKEND"] = "Agg"
    with tempfile.TemporaryDirectory(prefix="linear-to-neural-full-") as temporary:
        executed = Path(temporary) / "walkthrough.executed.ipynb"
        commands = (
            ("-m", "pytest", "-q"),
            ("-m", "pytest", "--import-mode=importlib", "-q"),
            (
                "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                str(root / "notebooks" / "01_project_walkthrough.ipynb"),
                "--output", str(executed), "--ExecutePreprocessor.timeout=1200",
            ),
        )
        for command in commands:
            _run(command, root=root, environment=environment)
    result["mode"] = "full"
    result["additional_commands"] = 3
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Проверить воспроизводимость репозитория.")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--quick", action="store_true", help="быстрые проверки для CI")
    modes.add_argument("--full", action="store_true", help="проверки и выполнение ноутбука")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    root = _repository_root()
    result = run_full_verification(root) if arguments.full else run_quick_verification(root)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
