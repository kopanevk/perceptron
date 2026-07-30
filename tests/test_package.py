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
