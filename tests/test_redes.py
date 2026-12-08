"""Las redes de RAM y de la CNN devuelven un valor por acción (9 acciones en Ms. Pac-Man)."""
import pytest
import torch

from agent_cnn import AgentCNN, CNN_DQN
from dqn import DQN

ACCIONES = 9


@pytest.mark.parametrize("lote", [1, 32])
def test_red_ram(lote):
    red = DQN(128, ACCIONES, 512)
    salida = red(torch.rand(lote, 128))
    assert salida.shape == (lote, ACCIONES)


@pytest.mark.parametrize("lote", [1, 32])
def test_red_cnn(lote):
    red = CNN_DQN(ACCIONES, 4, 512)
    imagenes = torch.randint(0, 256, (lote, 4, 84, 84), dtype=torch.uint8)
    salida = red(imagenes)
    assert salida.shape == (lote, ACCIONES)


@pytest.mark.parametrize("perfil", ["igual_ram_s1", "propia_ram_s1", "igual_cnn_s1"])
def test_red_con_el_entorno_real(perfil, carpeta_temporal):
    agente = AgentCNN(perfil)
    env = agente.crear_entorno()
    try:
        estado, _ = env.reset(seed=3000)
        red = agente.crear_red(env.observation_space.shape, env.action_space.n)
        x = torch.as_tensor(estado).unsqueeze(0)
        with torch.no_grad():
            salida = red(agente.preparar(x))
        assert env.action_space.n == ACCIONES
        assert salida.shape == (1, ACCIONES)
    finally:
        env.close()
