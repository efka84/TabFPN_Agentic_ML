"""Smoke tests for the project environment."""

import sys


def test_python_version() -> None:
    assert sys.version_info >= (3, 12)


def test_core_dependencies_import() -> None:
    import matplotlib  # noqa: F401
    import numpy  # noqa: F401
    import pandas  # noqa: F401
    import sklearn  # noqa: F401
    import tabpfn_client  # noqa: F401
