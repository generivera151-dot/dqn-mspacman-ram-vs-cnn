"""Utilidades comunes de los tests. Ningún test entrena ni juega partidas completas."""
import shutil
from pathlib import Path

import pytest
import yaml

RAIZ = Path(__file__).resolve().parent.parent

with open(RAIZ / "hyperparameters.yml", encoding="utf-8") as f:
    PERFILES = yaml.safe_load(f)


@pytest.fixture
def carpeta_temporal(tmp_path, monkeypatch):
    """Directorio de trabajo temporal con una copia de hyperparameters.yml.

    AgentCNN lee el YAML y crea runs/ en el directorio actual: así no se ensucia el repo.
    """
    shutil.copy(RAIZ / "hyperparameters.yml", tmp_path / "hyperparameters.yml")
    monkeypatch.chdir(tmp_path)
    return tmp_path
