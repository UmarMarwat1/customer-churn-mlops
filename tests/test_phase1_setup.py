from pathlib import Path

import fastapi  # noqa: F401
import pandas  # noqa: F401
import sklearn  # noqa: F401

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_phase1_layout_and_configuration_exist() -> None:
    expected_paths = [
        PROJECT_ROOT / "configs" / "base.yaml",
        PROJECT_ROOT / "requirements-train.txt",
        PROJECT_ROOT / "requirements-api.txt",
        PROJECT_ROOT / "requirements-dev.txt",
        PROJECT_ROOT / ".github" / "workflows" / "ci.yml",
    ]

    assert all(path.is_file() for path in expected_paths)

def test_core_packages_import() -> None:
    assert fastapi.__version__
    assert pandas.__version__
    assert sklearn.__version__

