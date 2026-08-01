import ast
import importlib.util
from pathlib import Path
import subprocess
import sys


def test_public_package_imports_work():
    from linear_to_neural.metrics import roc_auc_score_from_scratch
    from linear_to_neural.models import (
        LinearHingeClassifierFromScratch,
        LogisticRegressionFromScratch,
    )
    from linear_to_neural.preprocessing import StandardScalerFromScratch

    assert LogisticRegressionFromScratch.__name__ == "LogisticRegressionFromScratch"
    assert (
        LinearHingeClassifierFromScratch.__name__
        == "LinearHingeClassifierFromScratch"
    )
    assert StandardScalerFromScratch.__name__ == "StandardScalerFromScratch"
    assert callable(roc_auc_score_from_scratch)


def test_editable_install_is_importable_outside_repository(tmp_path):
    command = [
        sys.executable,
        "-c",
        "from linear_to_neural.models import LogisticRegressionFromScratch; "
        "print(LogisticRegressionFromScratch.__name__)",
    ]

    completed = subprocess.run(
        command,
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "LogisticRegressionFromScratch"


def test_public_module_objects_have_docstrings():
    source_root = Path(__file__).resolve().parents[1] / "src" / "linear_to_neural"
    missing = []
    for path in source_root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and not node.name.startswith("_")
                and ast.get_docstring(node) is None
            ):
                missing.append(f"{path.relative_to(source_root)}:{node.name}")

    assert missing == []


def test_runnable_module_registries_are_complete_and_importable():
    from experiments import EXPERIMENT_MODULES
    from tools import TOOL_MODULES

    root = Path(__file__).resolve().parents[1]

    def discovered_modules(package_name):
        return tuple(
            f"{package_name}.{path.stem}"
            for path in sorted((root / package_name).glob("*.py"))
            if path.stem != "__init__"
        )

    assert EXPERIMENT_MODULES == discovered_modules("experiments")
    assert TOOL_MODULES == discovered_modules("tools")
    assert all(
        importlib.util.find_spec(module_name) is not None
        for module_name in (*EXPERIMENT_MODULES, *TOOL_MODULES)
    )
    for module_name in (*EXPERIMENT_MODULES, *TOOL_MODULES):
        path = root / (module_name.replace(".", "/") + ".py")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "main"
            for node in tree.body
        ), module_name
