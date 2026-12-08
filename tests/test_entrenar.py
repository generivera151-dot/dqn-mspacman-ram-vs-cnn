"""entrenar.py lanza los mismos perfiles que los antiguos entrenar_*.bat (sin entrenar nada)."""
import subprocess
import sys

import pytest

import entrenar
from conftest import PERFILES, RAIZ


@pytest.mark.parametrize("grupo, perfiles", [
    ("cnn", ["igual_cnn_s1", "igual_cnn_s2", "igual_cnn_s3"]),
    ("ram", ["igual_ram_s1", "igual_ram_s2", "igual_ram_s3"]),
    ("ram_propia", ["propia_ram_s1", "propia_ram_s2", "propia_ram_s3"]),
])
def test_cada_grupo_entrena_sus_tres_perfiles(grupo, perfiles):
    assert entrenar.perfiles_de(grupo) == perfiles
    assert all(p in PERFILES for p in perfiles)


def test_solo_ram_propia_se_queda_en_el_procesador():
    assert entrenar.entorno_de("ram_propia")["CUDA_VISIBLE_DEVICES"] == "-1"
    for grupo in ("cnn", "ram"):
        assert entrenar.entorno_de(grupo).get("CUDA_VISIBLE_DEVICES") == \
            entrenar.os.environ.get("CUDA_VISIBLE_DEVICES")


def test_rechaza_un_grupo_desconocido():
    proceso = subprocess.run([sys.executable, "entrenar.py", "--grupo", "otro"],
                             cwd=RAIZ, capture_output=True, text=True)
    assert proceso.returncode != 0
