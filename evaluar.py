"""Evaluar un modelo sin exploración, siempre con las mismas partidas.

Sirve para los perfiles de RAM y de CNN (píxeles): se distinguen solos
(un perfil con "frame_stack" en el YAML es CNN).

Uso:
    python evaluar.py igual_cnn_s1 --modelo runs/igual_cnn_s1_checkpoints/paso03750000.pt
    python evaluar.py igual_ram_s1 --modelo runs/igual_ram_s1_checkpoints/paso03000000.pt
    python evaluar.py igual_ram_s1 --aleatorio                      # línea base: acciones al azar
    python evaluar.py igual_cnn_s1 --modelo <ruta.pt> --semilla-inicial 3000 --partidas 100

Semillas (las mismas que usa comparacion_final.py):
  - 1000-1029 (por defecto): "examen". Resultado en runs/evaluaciones.csv.
  - 2000-2099: validación.
  - 3000-3099: prueba final. Con una semilla inicial distinta de 1000, el resultado
    va aparte, a runs/evaluaciones_prueba.csv.

Para que RAM y CNN sean comparables, las dos juegan partidas completas, sin
exploración, repitiendo cada acción 4 fotogramas y con las acciones "pegajosas"
de ALE v5. En la CNN no hay movimientos vacíos aleatorios al inicio (noop_max = 0).
"""
import argparse
import csv
import os
import statistics
from datetime import datetime

import gymnasium as gym
import ale_py
import numpy as np
import torch
import yaml

gym.register_envs(ale_py)

parser = argparse.ArgumentParser(description="Evaluar un modelo sin exploración")
parser.add_argument("perfil", help="Perfil del YAML")
parser.add_argument("--partidas", type=int, default=30, help="Número de partidas")
parser.add_argument("--modelo", help="Ruta del .pt. Por defecto, el mejor modelo del perfil")
parser.add_argument("--aleatorio", action="store_true", help="Evaluar un agente que juega al azar")
parser.add_argument("--semilla-inicial", type=int, default=1000,
                    help="Primera semilla. 1000 = examen (por defecto); otra = prueba final aparte")
args = parser.parse_args()

with open("hyperparameters.yml", encoding="utf-8") as f:
    hp = yaml.safe_load(f)[args.perfil]

es_cnn = "frame_stack" in hp

if es_cnn:
    # ---- Perfil CNN: imágenes 84x84 en gris, 4 apiladas (igual que en el entrenamiento)
    from agent_cnn import CNN_DQN
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = gym.make(hp["env_id"], frameskip=1, **hp.get("env_make_params", {}))
    env = gym.wrappers.AtariPreprocessing(env, frame_skip=hp.get("frame_skip", 4),
                                          screen_size=84, grayscale_obs=True, noop_max=0)
    env = gym.wrappers.FrameStackObservation(env, stack_size=hp.get("frame_stack", 4))
else:
    # ---- Perfil RAM: los 128 números de la memoria del juego
    from dqn import DQN
    device = "cpu"
    env = gym.make(hp["env_id"], **hp.get("env_make_params", {}))
    escala = hp.get("state_scale", 1.0)

if args.aleatorio:
    ruta = "aleatorio"
    env.action_space.seed(0)
    red = None
else:
    ruta = args.modelo or os.path.join("runs", f"{args.perfil}.pt")
    if es_cnn:
        red = CNN_DQN(env.action_space.n, hp.get("frame_stack", 4), hp.get("hidden_dim", 512))
    else:
        red = DQN(env.observation_space.shape[0], env.action_space.n, hp["hidden_dim"])
    red.load_state_dict(torch.load(ruta, map_location=device))
    red.to(device)
    red.eval()

print(f"Evaluando {args.perfil} ({'CNN, píxeles' if es_cnn else 'RAM'}) en {device}: {ruta} "
      f"| semillas {args.semilla_inicial}-{args.semilla_inicial + args.partidas - 1}")

puntos = []
for i in range(args.partidas):
    state, _ = env.reset(seed=args.semilla_inicial + i)   # las mismas partidas para todos los modelos
    terminated = truncated = False
    total = 0.0
    while not (terminated or truncated):
        if red is None:
            accion = env.action_space.sample()
        else:
            with torch.no_grad():
                if es_cnn:
                    x = torch.from_numpy(np.asarray(state, dtype=np.uint8)).to(device)
                else:
                    x = torch.tensor(state, dtype=torch.float) / escala
                accion = red(x.unsqueeze(0)).squeeze().argmax().item()   # ε = 0
        state, r, terminated, truncated, _ = env.step(accion)
        total += float(r)
    puntos.append(total)
    print(f"Partida {i + 1}/{args.partidas}: {total:.0f}")
env.close()

media = statistics.mean(puntos)
desv = statistics.stdev(puntos) if len(puntos) > 1 else 0.0
error_tipico = desv / len(puntos) ** 0.5
print(f"\n{args.perfil}: media {media:.1f} ± {error_tipico:.1f} (error típico) | "
      f"desviación {desv:.1f} | mediana {statistics.median(puntos):.0f} | "
      f"mín {min(puntos):.0f} | máx {max(puntos):.0f}")

os.makedirs("runs", exist_ok=True)
columnas = ["fecha", "perfil", "modelo", "partidas", "media",
            "error_tipico", "desviacion", "mediana", "min", "max"]
fila = [f"{datetime.now():%Y-%m-%d %H:%M}", args.perfil, ruta, args.partidas,
        round(media, 1), round(error_tipico, 1), round(desv, 1),
        statistics.median(puntos), min(puntos), max(puntos)]
if args.semilla_inicial == 1000:
    archivo = os.path.join("runs", "evaluaciones.csv")
else:
    archivo = os.path.join("runs", "evaluaciones_prueba.csv")
    columnas.append("semilla_inicial")
    fila.append(args.semilla_inicial)
nuevo = not os.path.exists(archivo)
with open(archivo, "a", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter=";")
    if nuevo:
        w.writerow(columnas)
    w.writerow(fila)
print("Resultado añadido a", archivo)
