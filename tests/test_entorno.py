"""La preparación del entorno y el escalado de la entrada son idénticos en los tres scripts.

agent_cnn.py (entrenamiento), evaluar.py y comparacion_final.py crean cada uno su entorno
y escalan la entrada a su manera. evaluar.py y comparacion_final.py hacen todo su trabajo al
importarse, así que aquí no se importan: se extraen con `ast` los fragmentos exactos que crean
el entorno y escalan la entrada, y se ejecutan tal cual. Los scripts no se modifican.
"""
import ast
import random

import ale_py
import gymnasium as gym
import numpy as np
import pytest
import torch

from agent_cnn import AgentCNN
from conftest import PERFILES, RAIZ

gym.register_envs(ale_py)

SEMILLA = 3000      # primera partida de la prueba final
PASOS = 60


def _arbol(nombre):
    return ast.parse((RAIZ / nombre).read_text(encoding="utf-8"), filename=nombre)


def _es_nombre(nodo, nombre):
    return isinstance(nodo, ast.Name) and nodo.id == nombre


def _asignaciones_de_x(arbol):
    """Las expresiones `x = ...` que preparan la entrada de la red, en el orden del código."""
    return [n.value for n in ast.walk(arbol)
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and _es_nombre(n.targets[0], "x")]


# ----------------------------------------------------------------------
# evaluar.py: `es_cnn = ...` y el primer `if es_cnn:` a nivel de módulo crean `env` (y `escala`)
# ----------------------------------------------------------------------
ARBOL_EVALUAR = _arbol("evaluar.py")
_asignacion = next(n for n in ARBOL_EVALUAR.body if isinstance(n, ast.Assign)
                   and _es_nombre(n.targets[0], "es_cnn"))
_bloque = next(n for n in ARBOL_EVALUAR.body if isinstance(n, ast.If) and _es_nombre(n.test, "es_cnn"))
CODIGO_EVALUAR = compile(ast.Module(body=[_asignacion, _bloque], type_ignores=[]), "evaluar.py", "exec")


def entorno_evaluar(hp):
    espacio = {"hp": hp, "gym": gym, "torch": torch}
    exec(CODIGO_EVALUAR, espacio)
    return espacio["env"], espacio


# ----------------------------------------------------------------------
# comparacion_final.py: las funciones tipo_de y crear_entorno
# ----------------------------------------------------------------------
ARBOL_COMPARACION = _arbol("comparacion_final.py")
_funciones = [n for n in ARBOL_COMPARACION.body
              if isinstance(n, ast.FunctionDef) and n.name in ("tipo_de", "crear_entorno")]
assert len(_funciones) == 2
ESPACIO_COMPARACION = {"gym": gym}
exec(compile(ast.Module(body=_funciones, type_ignores=[]), "comparacion_final.py", "exec"),
     ESPACIO_COMPARACION)
_jugar = next(n for n in ARBOL_COMPARACION.body if isinstance(n, ast.FunctionDef) and n.name == "jugar")


# ----------------------------------------------------------------------
# Escalado de la entrada: el `x = ...` de cada script (CNN primero, RAM después)
# ----------------------------------------------------------------------
X_EVALUAR = _asignaciones_de_x(ARBOL_EVALUAR)
X_COMPARACION = _asignaciones_de_x(_jugar)


def _evaluar_expresion(expr, espacio, nombre):
    return eval(compile(ast.Expression(expr), nombre, "eval"), espacio)


# ----------------------------------------------------------------------
def _descripcion(env):
    """Cadena de wrappers con sus parámetros, y la configuración del juego ALE de debajo."""
    capas = []
    while True:
        datos = {a: getattr(env, a, None) for a in
                 ("frame_skip", "screen_size", "grayscale_obs", "noop_max", "stack_size")}
        capas.append((type(env).__name__, {k: v for k, v in datos.items() if v is not None}))
        if not hasattr(env, "env"):
            break
        env = env.env
    ale = env.unwrapped
    capas.append(("ALE", {"juego": ale.spec.id if ale.spec else None,
                          "frameskip": ale._frameskip, "obs_type": ale._obs_type}))
    return capas


def _partida(env, pasos=PASOS):
    """Observaciones y recompensas de una partida corta con acciones fijas."""
    azar = random.Random(0)
    estado, _ = env.reset(seed=SEMILLA)
    observaciones, recompensas = [np.asarray(estado)], []
    for _ in range(pasos):
        estado, r, terminado, truncado, _ = env.step(azar.randrange(env.action_space.n))
        observaciones.append(np.asarray(estado))
        recompensas.append(float(r))
        if terminado or truncado:
            break
    return observaciones, recompensas


@pytest.mark.parametrize("perfil", sorted(PERFILES))
def test_mismo_entorno_en_los_tres_scripts(perfil, carpeta_temporal):
    hp = PERFILES[perfil]
    agente = AgentCNN(perfil)
    envs = {
        "agent_cnn.py": agente.crear_entorno(),
        "evaluar.py": entorno_evaluar(hp)[0],
        "comparacion_final.py": ESPACIO_COMPARACION["crear_entorno"](hp),
    }
    try:
        descripciones = {nombre: _descripcion(env) for nombre, env in envs.items()}
        assert descripciones["evaluar.py"] == descripciones["agent_cnn.py"]
        assert descripciones["comparacion_final.py"] == descripciones["agent_cnn.py"]

        espacios = {nombre: env.observation_space for nombre, env in envs.items()}
        assert espacios["evaluar.py"] == espacios["agent_cnn.py"] == espacios["comparacion_final.py"]

        partidas = {nombre: _partida(env) for nombre, env in envs.items()}
        obs_agente, rec_agente = partidas["agent_cnn.py"]
        for nombre in ("evaluar.py", "comparacion_final.py"):
            obs, rec = partidas[nombre]
            assert rec == rec_agente, nombre
            assert len(obs) == len(obs_agente), nombre
            for a, b in zip(obs, obs_agente):
                np.testing.assert_array_equal(a, b, err_msg=nombre)
    finally:
        for env in envs.values():
            env.close()


def test_el_escalado_se_extrae_de_los_scripts():
    # Una rama para la CNN y otra para la RAM en cada script
    assert len(X_EVALUAR) == 2
    assert len(X_COMPARACION) == 2


@pytest.mark.parametrize("perfil", sorted(PERFILES))
def test_misma_entrada_a_la_red_en_los_tres_scripts(perfil, carpeta_temporal):
    hp = PERFILES[perfil]
    agente = AgentCNN(perfil)
    env = agente.crear_entorno()
    try:
        estado, _ = env.reset(seed=SEMILLA)
    finally:
        env.close()

    # Entrenamiento: los estados se guardan como uint8 y pasan por AgentCNN.preparar
    entrada_agente = agente.preparar(torch.from_numpy(np.asarray(estado, dtype=np.uint8)))
    # (La CNN divide entre 255 dentro de la red, igual en los tres scripts)

    _, espacio_eval = entorno_evaluar(hp)
    comunes = {"torch": torch, "np": np, "state": estado, "device": "cpu", "hp": hp}
    rama = 0 if not agente.es_ram else 1          # el `if` de cada script: CNN primero, RAM después
    assert espacio_eval["es_cnn"] == (not agente.es_ram)
    assert (ESPACIO_COMPARACION["tipo_de"](hp) == "CNN") == (not agente.es_ram)

    entradas = {
        "evaluar.py": _evaluar_expresion(X_EVALUAR[rama], {**comunes, **espacio_eval}, "evaluar.py"),
        "comparacion_final.py": _evaluar_expresion(X_COMPARACION[rama], comunes, "comparacion_final.py"),
    }
    for nombre, entrada in entradas.items():
        assert entrada.dtype == entrada_agente.dtype, nombre
        assert entrada.shape == entrada_agente.shape, nombre
        torch.testing.assert_close(entrada, entrada_agente, rtol=0, atol=0, msg=nombre)
