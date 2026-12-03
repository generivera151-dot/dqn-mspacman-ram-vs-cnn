"""Vídeos para la tesis y la defensa: cómo aprende el agente y RAM frente a CNN.

Dos modos:

1) PROGRESO: el mismo agente en distintos momentos de su entrenamiento, uno tras otro,
   con un rótulo que dice cuántos pasos llevaba y los puntos en directo.
       python grabar_aprendizaje.py progreso igual_cnn_s1
       python grabar_aprendizaje.py progreso igual_cnn_s1 --pasos 0.25,1,2,3.75
   Sin --pasos usa 0,25 · 0,5 · 1 · 2 · 3 M pasos y el checkpoint elegido por la validación
   (lo lee de runs/comparacion_final.csv).

2) COMPARAR: dos agentes jugando LA MISMA partida, uno al lado del otro.
       python grabar_aprendizaje.py comparar igual_ram_s1 igual_cnn_s1
   Usa el checkpoint elegido de cada perfil (runs/comparacion_final.csv).

Opciones comunes:
   --semilla 3000   partida que se juega (por defecto, la primera de la prueba final)
   --fps 30         velocidad del vídeo: 15 = tiempo real, 30 = el doble de rápido
   --max-segundos 75  recorta cada partida en el vídeo a esa duración de juego real

Los vídeos se guardan en runs/videos/. Las partidas se juegan sin exploración (ε = 0),
igual que en la evaluación.
"""
import argparse
import csv
import os
import re

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from agent_cnn import AgentCNN, device

ESCALA = 3                       # 160x210 -> 480x630
ALTO_RÓTULO = 86
FONDO = (17, 24, 39)
BLANCO = (243, 244, 246)
GRIS = (156, 163, 175)
AZUL = (96, 165, 250)


def fuente(tam, negrita=False):
    candidatas = (["arialbd.ttf", "DejaVuSans-Bold.ttf"] if negrita else []) + ["arial.ttf", "DejaVuSans.ttf"]
    for nombre in candidatas:
        try:
            return ImageFont.truetype(nombre, tam)
        except OSError:
            continue
    return ImageFont.load_default(size=tam)


F_GRANDE, F_MEDIA, F_PEQUE = fuente(26, True), fuente(20), fuente(16)


def millones(pasos):
    return (f"{pasos / 1e6:.2f}".rstrip("0").rstrip(".") + " M").replace(".", ",")


def miles(x):
    return f"{x:,.0f}".replace(",", ".")


def elegido_de(perfil):
    ruta = os.path.join("runs", "comparacion_final.csv")
    if os.path.exists(ruta):
        with open(ruta, encoding="utf-8") as f:
            for fila in csv.DictReader(f, delimiter=";"):
                if fila["perfil"] == perfil:
                    return os.path.normpath(fila["elegido"].replace("\\", "/"))
    return None


def ruta_checkpoint(perfil, pasos):
    return os.path.join("runs", f"{perfil}_checkpoints", f"paso{int(round(pasos)):08d}.pt")


def pasos_de(ruta):
    m = re.search(r"paso(\d+)\.pt$", ruta)
    return int(m.group(1)) if m else None


class Jugador:
    """Un agente (perfil + checkpoint) jugando una partida, fotograma a fotograma."""

    def __init__(self, perfil, ruta):
        self.agente = AgentCNN(perfil)
        self.env = self.agente.crear_entorno("video")
        forma = self.env.observation_space.shape
        self.red = self.agente.crear_red(forma, self.env.action_space.n).to(device)
        self.red.load_state_dict(torch.load(ruta, map_location=device))
        self.red.eval()
        self.tipo = "RAM" if self.agente.es_ram else "CNN"

    def empezar(self, semilla):
        estado, _ = self.env.reset(seed=semilla)
        self.estado = np.asarray(estado, dtype=np.uint8)
        self.puntos, self.terminado = 0.0, False
        return self.env.render()

    def paso(self):
        with torch.no_grad():
            x = torch.from_numpy(self.estado).unsqueeze(0).to(device)
            accion = int(self.red(self.agente.preparar(x)).argmax(dim=1).item())
        estado, r, term, trunc, _ = self.env.step(accion)
        self.estado = np.asarray(estado, dtype=np.uint8)
        self.puntos += float(r)
        self.terminado = term or trunc
        return self.env.render()

    def cerrar(self):
        self.env.close()


def con_rótulo(fotograma, titulo, detalle, puntos, apagado=False):
    img = Image.fromarray(fotograma).resize((fotograma.shape[1] * ESCALA, fotograma.shape[0] * ESCALA),
                                            Image.NEAREST)
    if apagado:
        img = Image.blend(img, Image.new("RGB", img.size, (0, 0, 0)), 0.55)
    lienzo = Image.new("RGB", (img.width, img.height + ALTO_RÓTULO), FONDO)
    lienzo.paste(img, (0, ALTO_RÓTULO))
    d = ImageDraw.Draw(lienzo)
    d.text((16, 12), titulo, font=F_GRANDE, fill=BLANCO)
    d.text((16, 50), detalle, font=F_PEQUE, fill=GRIS)
    texto = f"{miles(puntos)} pts"
    ancho = d.textlength(texto, font=F_GRANDE)
    d.text((img.width - 16 - ancho, 12), texto, font=F_GRANDE, fill=AZUL)
    return lienzo


def cartel(ancho, alto, lineas):
    img = Image.new("RGB", (ancho, alto), FONDO)
    d = ImageDraw.Draw(img)
    y = alto // 2 - 28 * len(lineas) // 2
    for i, (texto, f, color) in enumerate(lineas):
        w = d.textlength(texto, font=f)
        d.text(((ancho - w) / 2, y), texto, font=f, fill=color)
        y += 44 if i == 0 else 32
    return np.asarray(img)


def escribir(ruta, fps):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    return imageio.get_writer(ruta, fps=fps, macro_block_size=1, quality=8)


# ----------------------------------------------------------------------
def progreso(args):
    perfil = args.perfiles[0]
    if args.pasos:
        rutas = [ruta_checkpoint(perfil, float(p) * 1e6) for p in args.pasos.split(",")]
    else:
        rutas = [ruta_checkpoint(perfil, p) for p in (250_000, 500_000, 1_000_000, 2_000_000, 3_000_000)]
        elegido = elegido_de(perfil)
        if elegido and elegido not in rutas:
            rutas.append(elegido)
        rutas.sort(key=lambda r: pasos_de(r) or 0)
    rutas = [r for r in rutas if os.path.exists(r) or print(f"   (no existe, se salta: {r})")]
    if not rutas:
        raise SystemExit("No hay checkpoints para grabar.")

    elegido = elegido_de(perfil)
    max_fot = int(args.max_segundos * 15)
    salida = os.path.join("runs", "videos", f"{perfil}_progreso_semilla{args.semilla}.mp4")
    resumen = []
    with escribir(salida, args.fps) as video:
        for n, ruta in enumerate(rutas, start=1):
            j = Jugador(perfil, ruta)
            pasos = pasos_de(ruta)
            marca = "  ·  el elegido" if elegido and os.path.normpath(ruta) == elegido else ""
            titulo = f"{j.tipo} · tras {millones(pasos)} pasos"
            detalle = f"{perfil}  ·  partida {args.semilla}{marca}"
            f = j.empezar(args.semilla)
            ancho = f.shape[1] * ESCALA
            alto = f.shape[0] * ESCALA + ALTO_RÓTULO
            for _ in range(int(args.fps * 2)):          # cartel de 2 segundos
                video.append_data(cartel(ancho, alto, [
                    (f"Tras {millones(pasos)} pasos", F_GRANDE, BLANCO),
                    ("de entrenamiento", F_MEDIA, BLANCO),
                    (f"{j.tipo} · {perfil}", F_PEQUE, GRIS)]))
            fotogramas = 0
            while not j.terminado and fotogramas < max_fot:
                video.append_data(np.asarray(con_rótulo(f, titulo, detalle, j.puntos)))
                f = j.paso()
                fotogramas += 1
            recortada = not j.terminado
            final = con_rótulo(f, titulo, detalle, j.puntos, apagado=True)
            d = ImageDraw.Draw(final)
            texto = f"{'Recortada' if recortada else 'Fin'}: {miles(j.puntos)} puntos"
            w = d.textlength(texto, font=F_GRANDE)
            d.text(((final.width - w) / 2, final.height // 2), texto, font=F_GRANDE, fill=BLANCO)
            for _ in range(int(args.fps * 1.5)):
                video.append_data(np.asarray(final))
            resumen.append((pasos, j.puntos, recortada))
            print(f"   {millones(pasos):>8}: {miles(j.puntos)} puntos" + ("  (recortada)" if recortada else ""))
            j.cerrar()
    print(f"\nVídeo guardado: {salida}")


# ----------------------------------------------------------------------
def comparar(args):
    if len(args.perfiles) != 2:
        raise SystemExit("Para comparar hacen falta dos perfiles, por ejemplo: igual_ram_s1 igual_cnn_s1")
    jugadores = []
    for perfil in args.perfiles:
        ruta = elegido_de(perfil)
        if not ruta or not os.path.exists(ruta):
            raise SystemExit(f"No encuentro el checkpoint elegido de {perfil} en runs/comparacion_final.csv")
        jugadores.append((perfil, ruta, Jugador(perfil, ruta)))

    max_fot = int(args.max_segundos * 15)
    fot = [j.empezar(args.semilla) for _, _, j in jugadores]
    nombre = "_vs_".join(args.perfiles)
    salida = os.path.join("runs", "videos", f"comparar_{nombre}_semilla{args.semilla}.mp4")
    separacion = 12

    def componer(apagados=(False, False), finales=None):
        paneles = []
        for k, (perfil, ruta, j) in enumerate(jugadores):
            p = con_rótulo(fot[k], f"{j.tipo} · {millones(pasos_de(ruta))} pasos",
                           f"{perfil}  ·  misma partida ({args.semilla})", j.puntos, apagado=apagados[k])
            if finales and finales[k]:
                d = ImageDraw.Draw(p)
                w = d.textlength(finales[k], font=F_GRANDE)
                d.text(((p.width - w) / 2, p.height // 2), finales[k], font=F_GRANDE, fill=BLANCO)
            paneles.append(p)
        lienzo = Image.new("RGB", (paneles[0].width * 2 + separacion, paneles[0].height), (55, 65, 81))
        lienzo.paste(paneles[0], (0, 0))
        lienzo.paste(paneles[1], (paneles[0].width + separacion, 0))
        return np.asarray(lienzo)

    with escribir(salida, args.fps) as video:
        primero = componer()
        for _ in range(int(args.fps * 2)):
            video.append_data(cartel(primero.shape[1], primero.shape[0], [
                ("La misma partida, dos agentes", F_GRANDE, BLANCO),
                (f"{jugadores[0][2].tipo} ({args.perfiles[0]})  frente a  {jugadores[1][2].tipo} ({args.perfiles[1]})",
                 F_MEDIA, GRIS)]))
        fotogramas = 0
        while not all(j.terminado for _, _, j in jugadores) and fotogramas < max_fot:
            video.append_data(componer(apagados=tuple(j.terminado for _, _, j in jugadores),
                                       finales=[f"Fin: {miles(j.puntos)} puntos" if j.terminado else None
                                                for _, _, j in jugadores]))
            for k, (_, _, j) in enumerate(jugadores):
                if not j.terminado:
                    fot[k] = j.paso()
            fotogramas += 1
        finales = [f"{'Fin' if j.terminado else 'Recortada'}: {miles(j.puntos)} puntos" for _, _, j in jugadores]
        cierre = componer(apagados=(True, True), finales=finales)
        for _ in range(int(args.fps * 3)):
            video.append_data(cierre)
    for perfil, ruta, j in jugadores:
        print(f"   {perfil} ({millones(pasos_de(ruta))} pasos): {miles(j.puntos)} puntos"
              + ("" if j.terminado else "  (recortada)"))
        j.cerrar()
    print(f"\nVídeo guardado: {salida}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vídeos de aprendizaje y de comparación RAM vs CNN")
    parser.add_argument("modo", choices=["progreso", "comparar"])
    parser.add_argument("perfiles", nargs="+", help="Un perfil (progreso) o dos (comparar)")
    parser.add_argument("--pasos", help="Checkpoints en millones de pasos, separados por comas: 0.25,1,2,3.75")
    parser.add_argument("--semilla", type=int, default=3000, help="Partida que se juega (por defecto 3000)")
    parser.add_argument("--fps", type=int, default=30, help="15 = tiempo real; 30 = el doble de rápido")
    parser.add_argument("--max-segundos", type=float, default=75,
                        help="Duración máxima de cada partida en el vídeo, en segundos de juego real")
    args = parser.parse_args()
    (progreso if args.modo == "progreso" else comparar)(args)
