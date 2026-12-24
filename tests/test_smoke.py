"""Vérifie que l'environnement du projet est correctement installé."""

import importlib
import sys

import pytest


def test_python_version() -> None:
    assert sys.version_info >= (3, 11)


@pytest.mark.parametrize("module", ["streamlit", "matplotlib"])
def test_dependency_is_importable(module: str) -> None:
    importlib.import_module(module)
