"""Los 9 perfiles de hyperparameters.yml se cargan y son coherentes con el diseño del experimento."""
import pytest

from agent_cnn import AgentCNN
from conftest import PERFILES

GRUPOS = ["igual_ram", "igual_cnn", "propia_ram"]
ESPERADOS = [f"{g}_s{s}" for g in GRUPOS for s in (1, 2, 3)]


def test_estan_los_9_perfiles():
    assert sorted(PERFILES) == sorted(ESPERADOS)


@pytest.mark.parametrize("perfil", ESPERADOS)
def test_el_agente_carga_el_perfil(perfil, carpeta_temporal):
    agente = AgentCNN(perfil)
    assert agente.seed == PERFILES[perfil]["seed"]
    assert agente.max_steps == 5_000_000
    assert agente.checkpoint_every_steps == 250_000
    assert agente.es_ram == perfil.endswith(tuple(f"ram_s{s}" for s in (1, 2, 3)))


@pytest.mark.parametrize("grupo", GRUPOS)
def test_las_semillas_de_un_grupo_solo_difieren_en_la_semilla(grupo):
    perfiles = [PERFILES[f"{grupo}_s{s}"] for s in (1, 2, 3)]
    sin_semilla = [{k: v for k, v in p.items() if k != "seed"} for p in perfiles]
    assert sin_semilla[0] == sin_semilla[1] == sin_semilla[2]
    assert [p["seed"] for p in perfiles] == [1, 2, 3]


@pytest.mark.parametrize("perfil", ESPERADOS)
def test_los_valores_que_difieren_por_defecto_estan_fijados(perfil):
    """El agente y la evaluación no comparten los valores por defecto de noop_max y state_scale.

    Mientras cada perfil los fije de forma explícita, esa diferencia no influye.
    """
    hp = PERFILES[perfil]
    if hp.get("observacion") == "ram":
        assert hp["state_scale"] == 255
        assert "frame_stack" not in hp       # evaluar.py detecta la CNN por esta clave
    else:
        assert hp["observacion"] == "pixeles"
        assert hp["noop_max"] == 0
        assert "frame_stack" in hp
