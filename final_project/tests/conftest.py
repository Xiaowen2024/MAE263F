import importlib
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parent
for p in (PROJECT, REPO / "homework_3"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


@pytest.fixture(scope="session")
def hw3():
    """Homework 3 modules, used as the reference implementation."""
    return importlib.import_module("der_functions"), importlib.import_module("custom_der")
