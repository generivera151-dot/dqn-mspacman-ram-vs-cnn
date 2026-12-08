"""figura_tesis.py regenera la figura a partir de los CSV publicados en resultados/."""
import csv
import shutil
import statistics
import subprocess
import sys

import pytest

from conftest import RAIZ


def test_regenera_la_figura(tmp_path):
    # Copia aislada: sin runs/comparacion_final.csv, el script lee los CSV de resultados/
    shutil.copy(RAIZ / "figura_tesis.py", tmp_path)
    shutil.copytree(RAIZ / "resultados", tmp_path / "resultados",
                    ignore=shutil.ignore_patterns("*.png", "*.pdf"))
    proceso = subprocess.run([sys.executable, "figura_tesis.py"], cwd=tmp_path,
                             capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert proceso.returncode == 0, proceso.stderr
    assert "resultados/" in proceso.stdout
    for ext in ("png", "pdf"):
        figura = tmp_path / "runs" / f"figura_tesis.{ext}"
        assert figura.is_file() and figura.stat().st_size > 10_000


@pytest.mark.parametrize("grupo, media_readme", [
    ("igual_cnn", 2620.9),
    ("propia_ram", 1911.6),
    ("igual_ram", 1779.6),
])
def test_los_csv_dan_las_cifras_del_readme(grupo, media_readme):
    with open(RAIZ / "resultados" / "comparacion_final.csv", encoding="utf-8") as f:
        pruebas = [float(fila["prueba_100"]) for fila in csv.DictReader(f, delimiter=";")
                   if fila["grupo"] == grupo]
    assert len(pruebas) == 3
    assert round(statistics.mean(pruebas), 1) == media_readme
