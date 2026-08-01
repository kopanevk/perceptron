"""Узкая проверка лишних англицизмов в русскоязычной документации."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


UNDESIRED_WORDS = (
    "metrics",
    "dataset",
    "pipeline",
    "baseline",
    "benchmark",
    "features",
    "target",
    "threshold",
    "training",
    "validation",
    "inference",
    "report",
    "artifacts",
    "workflow",
    "framework",
)

_INLINE_CODE = re.compile(r"`[^`]*`")
_URL = re.compile(r"https?://\S+")
_FILE_TOKEN = re.compile(
    r"(?<!\w)[\w./-]+\.(?:md|py|ipynb|csv|json|toml|ya?ml|png|txt)(?!\w)",
    re.IGNORECASE,
)
_WORD_PATTERN = re.compile(
    r"\b(" + "|".join(map(re.escape, UNDESIRED_WORDS)) + r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, order=True)
class DocumentationFinding:
    source: str
    location: str
    word: str
    excerpt: str


def _remove_technical_context(line: str) -> str:
    line = _INLINE_CODE.sub(" ", line)
    line = _URL.sub(" ", line)
    return _FILE_TOKEN.sub(" ", line)


def analyze_markdown_text(
    text: str,
    *,
    source: Path,
    location_prefix: str = "строка",
) -> list[DocumentationFinding]:
    findings: list[DocumentationFinding] = []
    inside_fence = False
    for line_number, original_line in enumerate(text.splitlines(), start=1):
        if original_line.lstrip().startswith("```"):
            inside_fence = not inside_fence
            continue
        if inside_fence:
            continue
        searchable = _remove_technical_context(original_line)
        matches = sorted(_WORD_PATTERN.finditer(searchable), key=lambda match: match.start())
        for match in matches:
            findings.append(
                DocumentationFinding(
                    source=str(source),
                    location=f"{location_prefix} {line_number}",
                    word=match.group(1).lower(),
                    excerpt=original_line.strip(),
                )
            )
    return findings


def analyze_notebook(path: Path) -> list[DocumentationFinding]:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    findings: list[DocumentationFinding] = []
    for cell_number, cell in enumerate(notebook.get("cells", []), start=1):
        if cell.get("cell_type") != "markdown":
            continue
        text = "".join(cell.get("source", []))
        findings.extend(
            analyze_markdown_text(
                text,
                source=path,
                location_prefix=f"ячейка {cell_number}, строка",
            )
        )
    return findings


def documentation_paths(root: Path) -> Iterable[Path]:
    for name in ("README.md", "AUDIT.md", "CONTRIBUTING.md"):
        path = root / name
        if path.is_file():
            yield path
    notebook = root / "notebooks" / "01_project_walkthrough.ipynb"
    if notebook.is_file():
        yield notebook


def collect_documentation_findings(root: Path) -> list[DocumentationFinding]:
    findings: list[DocumentationFinding] = []
    for path in documentation_paths(root):
        if path.suffix == ".ipynb":
            findings.extend(analyze_notebook(path))
        else:
            findings.extend(
                analyze_markdown_text(path.read_text(encoding="utf-8"), source=path)
            )
    return sorted(findings)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Проверить русскую прозу в документации проекта."
    )
    parser.add_argument(
        "--root", type=Path, default=Path.cwd(), help="корень репозитория"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    findings = collect_documentation_findings(arguments.root.resolve())
    if findings:
        for item in findings:
            print(f"{item.source}:{item.location}: {item.word}: {item.excerpt}")
        print(f"Найдено нежелательных слов: {len(findings)}")
        return 1
    print("Русскоязычная документация прошла проверку.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
