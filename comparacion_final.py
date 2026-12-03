"""Comparación justa entre grupos de entrenamiento: mismo código, mismo presupuesto, mismas semillas.

Grupos (un grupo = un perfil sin su "_sN"; cada _s1, _s2, _s3 es una semilla):
  igual_ram   RAM con la configuración común
  igual_cnn   CNN (píxeles) con la configuración común
  propia_ram  RAM con su propia configuración (la del primer agente de RAM del proyecto)
Comparando igual_ram con igual_cnn se mide el efecto de la ENTRADA;
comparando igual_ram con propia_ram, el efecto de la CONFIGURACIÓN.

Para cada perfil del experimento (por defecto, los que empiezan por "igual_" o "propia_"):
  1. EXAMEN:     cada checkpoint (paso00250000.pt, paso00500000.pt, ...) juega
                 30 partidas (semillas 1000-1029), sin exploración.
  2. VALIDACIÓN: los 3 mejores del examen juegan 100 partidas nuevas (semillas 2000-2099).
                 El de mejor validación es el elegido de ese perfil (de esa semilla).
  3. PRUEBA:     el elegido juega otras 100 partidas que nunca se usaron para elegir
                 nada (semillas 3000-3099). ESTA es la nota que se informa.

Al final compara la media de la PRUEBA entre semillas, grupo contra grupo.
La unidad de comparación es la semilla de entrenamiento (cada perfil _s1, _s2, _s3
es un entrenamiento independiente), no la partida.

Los resultados se guardan en runs/comparacion_cache.csv: si lo vuelves a lanzar
(por ejemplo, cuando terminen más entrenamientos), no repite lo que ya hizo.

Salidas:
  runs/comparacion_final.csv   una fila por perfil (semilla)
  runs/comparacion_final.txt   resumen por grupo y comparaciones por pares
  runs/comparacion_final.png   curvas de aprendizaje + resultado final

Uso:
    python comparacion_final.py
    python comparacion_final.py --prefijos igual_ --candidatos 3
"""
import argparse
import csv
import glob
import hashlib
import itertools
import math
import os
import re
import statistics

import gymnasium as gym
import ale_py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from dqn import DQN
from agent_cnn import CNN_DQN

gym.register_envs(ale_py)

parser = argparse.ArgumentParser(description="Comparación justa entre grupos (RAM / CNN / configuraciones)")
parser.add_argument("--prefijos", default="igual_,propia_",
                    help="Perfiles del YAML que entran, separados por comas (por defecto: igual_,propia_)")
parser.add_argument("--candidatos", type=int, default=3, help="Candidatos por perfil que pasan a validación")
parser.add_argument("--partidas-examen", type=int, default=30)
parser.add_argument("--partidas-validacion", type=int, default=100)
parser.add_argument("--partidas-prueba", type=int, default=100)
args = parser.parse_args()

SEMILLA = {"examen": 1000, "validacion": 2000, "prueba": 3000}
PARTIDAS = {"examen": args.partidas_examen, "validacion": args.partidas_validacion,
            "prueba": args.partidas_prueba}

with open("hyperparameters.yml", encoding="utf-8") as f:
    TODOS_HP = yaml.safe_load(f)


def tipo_de(hp):
    return "RAM" if hp.get("observacion") == "ram" else "CNN"


NOMBRE_GRUPO = {"igual_ram": "RAM · config. común",
                "igual_cnn": "CNN · config. común",
                "propia_ram": "RAM · config. propia"}
COLOR_GRUPO = {"igual_ram": "#3b82f6", "igual_cnn": "#ea580c", "propia_ram": "#7c3aed"}
OTROS_COLORES = itertools.cycle(["#16a34a", "#db2777", "#0891b2", "#ca8a04"])


def grupo_de(perfil):
    return re.sub(r"_s\d+$", "", perfil)


def nombre_grupo(g):
    return NOMBRE_GRUPO.get(g, g)


def color_grupo(g):
    if g not in COLOR_GRUPO:
        COLOR_GRUPO[g] = next(OTROS_COLORES)
    return COLOR_GRUPO[g]


# ----------------------------------------------------------------------
# Estadística (sin scipy): t de Welch y prueba de permutaciones exacta
# ----------------------------------------------------------------------
def _betacf(a, b, x):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def beta_incompleta(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    ln = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(ln) * _betacf(a, b, x) / a
    return 1.0 - math.exp(ln) * _betacf(b, a, 1 - x) / b


def welch(x, y):
    """t de Welch, grados de libertad y p bilateral."""
    vx, vy = statistics.variance(x) / len(x), statistics.variance(y) / len(y)
    t = (statistics.mean(x) - statistics.mean(y)) / math.sqrt(vx + vy)
    gl = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    return t, gl, beta_incompleta(gl / 2, 0.5, gl / (gl + t * t))


def permutaciones(x, y):
    """p bilateral exacto: ¿cuántas formas de repartir las semillas dan una diferencia igual o mayor?"""
    todos, n = x + y, len(x)
    obs = abs(statistics.mean(x) - statistics.mean(y))
    total = extremos = 0
    for idx in itertools.combinations(range(len(todos)), n):
        a = [todos[i] for i in idx]
        b = [todos[i] for i in range(len(todos)) if i not in idx]
        total += 1
        extremos += abs(statistics.mean(a) - statistics.mean(b)) >= obs - 1e-9
    return extremos / total, 1 / total * 2 if total else float("nan")


# ----------------------------------------------------------------------
# Entorno y red de evaluación: IGUAL que en evaluar.py
# ----------------------------------------------------------------------
def crear_entorno(hp):
    if tipo_de(hp) == "CNN":
        env = gym.make(hp["env_id"], frameskip=1, **hp.get("env_make_params", {}))
        env = gym.wrappers.AtariPreprocessing(env, frame_skip=hp.get("frame_skip", 4),
                                              screen_size=84, grayscale_obs=True, noop_max=0)
        return gym.wrappers.FrameStackObservation(env, stack_size=hp.get("frame_stack", 4))
    return gym.make(hp["env_id"], **hp.get("env_make_params", {}))


def jugar(hp, ruta, semilla_inicial, partidas):
    """Devuelve la lista de puntos. ruta=None -> agente aleatorio."""
    cnn = tipo_de(hp) == "CNN"
    device = "cuda" if (cnn and torch.cuda.is_available()) else "cpu"
    env = crear_entorno(hp)
    red = None
    if ruta is not None:
        if cnn:
            red = CNN_DQN(env.action_space.n, hp.get("frame_stack", 4), hp.get("hidden_dim", 512))
        else:
            red = DQN(env.observation_space.shape[0], env.action_space.n, hp["hidden_dim"])
        red.load_state_dict(torch.load(ruta, map_location=device))
        red.to(device)
        red.eval()
    else:
        env.action_space.seed(0)

    puntos = []
    for i in range(partidas):
        state, _ = env.reset(seed=semilla_inicial + i)
        terminated = truncated = False
        total = 0.0
        while not (terminated or truncated):
            if red is None:
                accion = env.action_space.sample()
            else:
                with torch.no_grad():
                    if cnn:
                        x = torch.from_numpy(np.asarray(state, dtype=np.uint8)).to(device)
                    else:
                        x = torch.tensor(state, dtype=torch.float) / hp.get("state_scale", 1.0)
                    accion = red(x.unsqueeze(0)).squeeze().argmax().item()
            state, r, terminated, truncated, _ = env.step(accion)
            total += float(r)
        puntos.append(total)
    env.close()
    return puntos


def huella(ruta):
    pesos = torch.load(ruta, map_location="cpu")
    h = hashlib.sha1()
    for nombre in sorted(pesos):
        h.update(nombre.encode())
        h.update(pesos[nombre].numpy().tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------
# Caché: no repetir partidas ya jugadas
# ----------------------------------------------------------------------
RUTA_CACHE = os.path.join("runs", "comparacion_cache.csv")
COLUMNAS_CACHE = ["fase", "perfil", "modelo", "huella", "semilla_inicial", "partidas",
                  "media", "error_tipico", "desviacion"]
cache = {}
if os.path.exists(RUTA_CACHE):
    with open(RUTA_CACHE, encoding="utf-8") as f:
        for fila in csv.DictReader(f, delimiter=";"):
            cache[(fila["huella"], int(fila["semilla_inicial"]), int(fila["partidas"]))] = fila


def nota(fase, perfil, hp, ruta, h):
    clave = (h, SEMILLA[fase], PARTIDAS[fase])
    if clave in cache:
        fila = cache[clave]
        return float(fila["media"]), float(fila["error_tipico"])
    puntos = jugar(hp, ruta, SEMILLA[fase], PARTIDAS[fase])
    media = statistics.mean(puntos)
    desv = statistics.stdev(puntos) if len(puntos) > 1 else 0.0
    error = desv / len(puntos) ** 0.5
    fila = {"fase": fase, "perfil": perfil, "modelo": ruta, "huella": h,
            "semilla_inicial": SEMILLA[fase], "partidas": PARTIDAS[fase],
            "media": round(media, 1), "error_tipico": round(error, 1), "desviacion": round(desv, 1)}
    nuevo = not os.path.exists(RUTA_CACHE)
    with open(RUTA_CACHE, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS_CACHE, delimiter=";")
        if nuevo:
            w.writeheader()
        w.writerow(fila)
    cache[clave] = fila
    return media, error


def pasos_de(ruta):
    return int(re.search(r"paso(\d+)\.pt$", ruta).group(1))


def millones(pasos):
    return f"{pasos / 1e6:.2f}".rstrip("0").rstrip(".") + " M"


# ----------------------------------------------------------------------
# 1-3. Examen, validación y prueba, perfil por perfil
# ----------------------------------------------------------------------
prefijos = tuple(p.strip() for p in args.prefijos.split(",") if p.strip())
perfiles = sorted(p for p in TODOS_HP if p.startswith(prefijos))
if not perfiles:
    raise SystemExit(f"No hay perfiles que empiecen por {prefijos} en hyperparameters.yml")

resultados = []          # uno por perfil
curvas = {}              # perfil -> [(pasos, nota examen)]

for perfil in perfiles:
    hp = TODOS_HP[perfil]
    tipo = tipo_de(hp)
    rutas = sorted(glob.glob(os.path.join("runs", f"{perfil}_checkpoints", "paso*.pt")), key=pasos_de)
    print(f"\n=== {perfil} ({tipo}): {len(rutas)} checkpoints ===")
    if not rutas:
        print("   Sin checkpoints todavía: se salta.")
        continue

    examinados = []
    for n, ruta in enumerate(rutas, start=1):
        h = huella(ruta)
        media, error = nota("examen", perfil, hp, ruta, h)
        examinados.append({"ruta": ruta, "huella": h, "pasos": pasos_de(ruta),
                           "examen": media, "error_examen": error})
        print(f"   examen [{n}/{len(rutas)}] {millones(pasos_de(ruta)):>7}: {media:7.1f} ± {error:.1f}")
    curvas[perfil] = [(c["pasos"], c["examen"]) for c in examinados]

    candidatos = sorted(examinados, key=lambda c: -c["examen"])[:args.candidatos]
    for c in candidatos:
        c["validacion"], c["error_validacion"] = nota("validacion", perfil, hp, c["ruta"], c["huella"])
        print(f"   validación {millones(c['pasos']):>7}: examen {c['examen']:.0f} -> "
              f"{c['validacion']:.0f} ± {c['error_validacion']:.0f}")
    elegido = max(candidatos, key=lambda c: c["validacion"])

    elegido["prueba"], elegido["error_prueba"] = nota("prueba", perfil, hp, elegido["ruta"], elegido["huella"])
    print(f"   ELEGIDO {millones(elegido['pasos'])} -> PRUEBA {elegido['prueba']:.0f} ± {elegido['error_prueba']:.0f}")

    resultados.append({"perfil": perfil, "grupo": grupo_de(perfil), "tipo": tipo, "semilla": hp.get("seed", ""),
                       "checkpoints": len(rutas), "ultimo_paso": rutas and pasos_de(rutas[-1]),
                       **{k: elegido[k] for k in ("ruta", "pasos", "examen", "validacion",
                                                  "error_validacion", "prueba", "error_prueba")}})

# Línea base: agente aleatorio en las partidas de prueba
hp_ram = next((TODOS_HP[p] for p in perfiles if tipo_de(TODOS_HP[p]) == "RAM"), TODOS_HP[perfiles[0]])
clave_azar = ("aleatorio", SEMILLA["prueba"], PARTIDAS["prueba"])
if clave_azar in cache:
    azar = float(cache[clave_azar]["media"])
else:
    puntos = jugar(hp_ram, None, SEMILLA["prueba"], PARTIDAS["prueba"])
    azar = statistics.mean(puntos)
    fila = {"fase": "prueba", "perfil": "aleatorio", "modelo": "aleatorio", "huella": "aleatorio",
            "semilla_inicial": SEMILLA["prueba"], "partidas": PARTIDAS["prueba"],
            "media": round(azar, 1),
            "error_tipico": round(statistics.stdev(puntos) / len(puntos) ** 0.5, 1),
            "desviacion": round(statistics.stdev(puntos), 1)}
    nuevo = not os.path.exists(RUTA_CACHE)
    with open(RUTA_CACHE, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS_CACHE, delimiter=";")
        if nuevo:
            w.writeheader()
        w.writerow(fila)

if not resultados:
    raise SystemExit("Todavía no hay ningún perfil con checkpoints.")

# ----------------------------------------------------------------------
# 4. Resumen por grupo, con la semilla de entrenamiento como unidad
# ----------------------------------------------------------------------
with open(os.path.join("runs", "comparacion_final.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["perfil", "grupo", "tipo", "semilla", "checkpoints", "ultimo_paso", "elegido", "pasos_elegido",
                "examen_30", "validacion_100", "error_validacion", "prueba_100", "error_prueba"])
    for r in resultados:
        w.writerow([r["perfil"], r["grupo"], r["tipo"], r["semilla"], r["checkpoints"], r["ultimo_paso"],
                    r["ruta"], r["pasos"], round(r["examen"], 1), round(r["validacion"], 1),
                    round(r["error_validacion"], 1), round(r["prueba"], 1), round(r["error_prueba"], 1)])

grupos = []
for r in resultados:
    if r["grupo"] not in grupos:
        grupos.append(r["grupo"])
orden = ["igual_ram", "propia_ram", "igual_cnn"]
grupos.sort(key=lambda g: orden.index(g) if g in orden else len(orden))

lineas = ["COMPARACIÓN JUSTA ENTRE GRUPOS",
          f"Prueba: {PARTIDAS['prueba']} partidas por modelo (semillas {SEMILLA['prueba']}-"
          f"{SEMILLA['prueba'] + PARTIDAS['prueba'] - 1}), sin exploración",
          f"Agente aleatorio en esas partidas: {azar:.1f}", ""]
notas_de, resumen = {}, {}
for g in grupos:
    notas = [r["prueba"] for r in resultados if r["grupo"] == g]
    notas_de[g] = notas
    media = statistics.mean(notas)
    error = statistics.stdev(notas) / len(notas) ** 0.5 if len(notas) > 1 else float("nan")
    resumen[g] = (media, error, len(notas))
    detalle = ", ".join(f"{x:.0f}" for x in notas)
    lineas.append(f"{nombre_grupo(g):<24} media {media:7.1f} ± {error:5.1f} "
                  f"(e.t. entre {len(notas)} semillas) | por semilla: {detalle}")

pares = [(a, b) for a, b in itertools.combinations(grupos, 2)
         if len(notas_de[a]) > 1 and len(notas_de[b]) > 1]
if pares:
    lineas += ["", "Comparaciones por pares (la semilla de entrenamiento es la unidad):"]
for a, b in pares:
    (ma, ea, na), (mb, eb, nb) = resumen[a], resumen[b]
    gana, pierde = (a, b) if ma >= mb else (b, a)
    dif = abs(ma - mb)
    n_se = dif / math.sqrt(ea ** 2 + eb ** 2)
    t, gl, p_welch = welch(notas_de[gana], notas_de[pierde])
    p_perm, p_min = permutaciones(notas_de[gana], notas_de[pierde])
    separadas = min(notas_de[gana]) > max(notas_de[pierde])
    lineas.append(f"  {nombre_grupo(gana)} > {nombre_grupo(pierde)}: +{dif:.0f} puntos = {n_se:.1f} e.t. | "
                  f"Welch t = {t:.2f} (gl {gl:.1f}), p = {p_welch:.3f} | permutación p = {p_perm:.3f} "
                  f"(mínimo posible {p_min:.3f})"
                  + (" | todas sus semillas por encima" if separadas else ""))

if min(n for _, _, n in resumen.values()) < 3:
    lineas.append("Ojo: algún grupo tiene menos de 3 semillas; el error típico es poco fiable.")
maximo = max(x["ultimo_paso"] for x in resultados)
incompletos = [r["perfil"] for r in resultados if r["ultimo_paso"] < maximo]
if incompletos:
    lineas.append(f"Ojo: estos entrenamientos aún no han llegado al final: {', '.join(incompletos)}")

texto = "\n".join(lineas)
print("\n" + texto)
with open(os.path.join("runs", "comparacion_final.txt"), "w", encoding="utf-8") as f:
    f.write(texto + "\n")

# ----------------------------------------------------------------------
# 5. Gráfica: curvas de aprendizaje (examen) + resultado final (prueba)
# ----------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [2, 1.1]})

ya = set()
for perfil, puntos in curvas.items():
    g = grupo_de(perfil)
    ax1.plot([p / 1e6 for p, _ in puntos], [v for _, v in puntos], color=color_grupo(g), alpha=0.75,
             linewidth=1.6, marker="o", markersize=3, label=nombre_grupo(g) if g not in ya else None)
    ya.add(g)
ax1.axhline(azar, color="#94a3b8", linestyle="--", linewidth=1, label="aleatorio")
ax1.set_xlabel("Pasos de entrenamiento (millones)")
ax1.set_ylabel(f"Media en el examen ({PARTIDAS['examen']} partidas)")
ax1.set_title("Curvas de aprendizaje (una línea por semilla)", loc="left")
ax1.grid(alpha=0.3)
ax1.legend(frameon=False)

for i, g in enumerate(grupos):
    notas = notas_de[g]
    media, error, _ = resumen[g]
    col = color_grupo(g)
    ax2.bar(i, media, color=col, alpha=0.3, width=0.62)
    xs = [i + d for d in np.linspace(-0.16, 0.16, len(notas))] if len(notas) > 1 else [i]
    ax2.scatter(xs, notas, color=col, zorder=3, s=40)
    if not np.isnan(error):
        ax2.errorbar(i + 0.24, media, yerr=2 * error, color=col, capsize=6, linewidth=2)
    ax2.annotate(f"{media:,.0f}".replace(",", "."), (i, media), textcoords="offset points",
                 xytext=(0, 8), ha="center", color=col, fontsize=11, fontweight="bold")
ax2.axhline(azar, color="#94a3b8", linestyle="--", linewidth=1)
ax2.set_xticks(range(len(grupos)))
ax2.set_xticklabels([nombre_grupo(g).replace(" · ", "\n") for g in grupos])
ax2.set_ylabel(f"Prueba final ({PARTIDAS['prueba']} partidas nuevas)")
ax2.set_title("Resultado final (puntos = semillas, barra = ± 2 e.t.)", loc="left", fontsize=10)
ax2.grid(axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig(os.path.join("runs", "comparacion_final.png"), dpi=120)
print("\nDetalle: runs/comparacion_final.csv · Resumen: runs/comparacion_final.txt · Gráfica: runs/comparacion_final.png")
