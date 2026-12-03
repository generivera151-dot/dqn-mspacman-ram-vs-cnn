"""Figura final de la tesis: comparación RAM vs CNN (no juega ninguna partida).

Lee runs/comparacion_cache.csv y runs/comparacion_final.csv (los que genera
comparacion_final.py); si no existen, usa los publicados en resultados/. Guarda:
  runs/figura_tesis.png   (300 ppp, para Word)
  runs/figura_tesis.pdf   (vectorial, para LaTeX o para imprimir)

(a) Curvas de aprendizaje: media del examen entre las 3 semillas de cada grupo,
    con una franja de la peor a la mejor semilla.
(b) Prueba final: cada punto es una semilla; la raya es la media y la barra
    vertical ± 2 errores típicos entre semillas.

Uso:
    python figura_tesis.py
"""
import csv
import os
import re
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

GRUPOS = ["igual_ram", "propia_ram", "igual_cnn"]           # orden de izquierda a derecha
NOMBRE = {"igual_ram": "RAM · config. común",
          "propia_ram": "RAM · config. propia",
          "igual_cnn": "CNN · config. común"}
COLOR = {"igual_ram": "#9ca3af", "propia_ram": "#4b5563", "igual_cnn": "#2563eb"}
CORTO = {"igual_ram": "RAM\nconfig. común", "propia_ram": "RAM\nconfig. propia", "igual_cnn": "CNN\nconfig. común"}
LINEA = {"igual_ram": "--", "propia_ram": "-", "igual_cnn": "-"}


def miles(x, _=None):
    """1234.5 -> '1.235' (formato español)."""
    return f"{x:,.0f}".replace(",", ".")


# ----------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------
CARPETA = "runs" if os.path.exists(os.path.join("runs", "comparacion_final.csv")) else "resultados"
print(f"Leyendo los CSV de {CARPETA}/")
os.makedirs("runs", exist_ok=True)
examen = {}                                   # (grupo, pasos) -> [notas de las semillas]
azar = None
with open(os.path.join(CARPETA, "comparacion_cache.csv"), encoding="utf-8") as f:
    for fila in csv.DictReader(f, delimiter=";"):
        if fila["perfil"] == "aleatorio" and fila["fase"] == "prueba":
            azar = float(fila["media"])
        if fila["fase"] != "examen":
            continue
        grupo = re.sub(r"_s\d+$", "", fila["perfil"])
        m = re.search(r"paso(\d+)\.pt", fila["modelo"])
        if grupo in GRUPOS and m:
            examen.setdefault((grupo, int(m.group(1))), []).append(float(fila["media"]))

prueba = {g: [] for g in GRUPOS}
with open(os.path.join(CARPETA, "comparacion_final.csv"), encoding="utf-8") as f:
    for fila in csv.DictReader(f, delimiter=";"):
        if fila["grupo"] in prueba:
            prueba[fila["grupo"]].append(float(fila["prueba_100"]))

# ----------------------------------------------------------------------
# Figura
# ----------------------------------------------------------------------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#6b7280", "axes.labelcolor": "#111827",
                     "xtick.color": "#374151", "ytick.color": "#374151"})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.85, 1.2]})

# (a) Curvas de aprendizaje
for g in GRUPOS:
    pasos = sorted(p for (gg, p) in examen if gg == g)
    if not pasos:
        continue
    xs = [p / 1e6 for p in pasos]
    medias = [statistics.mean(examen[(g, p)]) for p in pasos]
    bajos = [min(examen[(g, p)]) for p in pasos]
    altos = [max(examen[(g, p)]) for p in pasos]
    ax1.fill_between(xs, bajos, altos, color=COLOR[g], alpha=0.13 if g != "igual_cnn" else 0.18, linewidth=0)
    ax1.plot(xs, medias, LINEA[g], color=COLOR[g], linewidth=2.4 if g == "igual_cnn" else 1.7,
             marker="o", markersize=3)
    ax1.annotate(NOMBRE[g], (xs[-1], medias[-1]), xytext=(8, 0), textcoords="offset points",
                 va="center", color=COLOR[g] if g == "igual_cnn" else "#374151",
                 fontweight="bold" if g == "igual_cnn" else "normal")
if azar is not None:
    ax1.axhline(azar, color="#9ca3af", linestyle=":", linewidth=1)
    ax1.annotate("agente aleatorio", (5, azar), xytext=(0, 4), textcoords="offset points",
                 ha="right", va="bottom", color="#6b7280", fontsize=9)
ax1.set_xlim(0.1, 5.0)
ax1.set_ylim(0, None)
ax1.set_xlabel("Pasos de entrenamiento (millones)")
ax1.set_ylabel("Media del examen (30 partidas)")
ax1.yaxis.set_major_formatter(FuncFormatter(miles))
ax1.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
ax1.grid(axis="y", color="#e5e7eb", linewidth=0.8)
ax1.set_title("(a) Curvas de aprendizaje (media de 3 semillas; franja: peor–mejor)",
              loc="left", fontsize=10.5)

# (b) Prueba final
for i, g in enumerate(GRUPOS):
    notas = prueba[g]
    if not notas:
        continue
    media = statistics.mean(notas)
    et = statistics.stdev(notas) / len(notas) ** 0.5 if len(notas) > 1 else 0
    desp = [-0.12, 0.0, 0.12][:len(notas)] if len(notas) <= 3 else [0] * len(notas)
    ax2.scatter([i + d for d in desp], notas, color=COLOR[g], s=36, zorder=3, alpha=0.9)
    ax2.hlines(media, i - 0.26, i + 0.26, color=COLOR[g], linewidth=2.6, zorder=2)
    ax2.errorbar(i + 0.33, media, yerr=2 * et, color=COLOR[g], capsize=4, linewidth=1.4)
    ax2.annotate(miles(media), (i + 0.33, media + 2 * et), xytext=(0, 6),
                 textcoords="offset points", ha="center", va="bottom", color=COLOR[g] if g == "igual_cnn" else "#374151",
                 fontweight="bold")
if azar is not None:
    ax2.axhline(azar, color="#9ca3af", linestyle=":", linewidth=1)
ax2.set_xticks(range(len(GRUPOS)))
ax2.set_xticklabels([CORTO[g] for g in GRUPOS], fontsize=9)
ax2.set_xlim(-0.5, len(GRUPOS) - 0.35)
ax2.set_ylim(0, max(max(v) for v in prueba.values() if v) * 1.12)
ax2.set_ylabel("Prueba final (100 partidas nuevas)")
ax2.yaxis.set_major_formatter(FuncFormatter(miles))
ax2.grid(axis="y", color="#e5e7eb", linewidth=0.8)
ax2.set_title("(b) Prueba final por semilla y media ± 2 e.t.", loc="left", fontsize=10.5)

fig.tight_layout()
for ext, dpi in (("png", 300), ("pdf", None)):
    ruta = os.path.join("runs", f"figura_tesis.{ext}")
    fig.savefig(ruta, dpi=dpi, bbox_inches="tight")
    print("Guardada:", ruta)
