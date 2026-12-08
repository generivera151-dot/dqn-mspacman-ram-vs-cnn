"""
entrenar.py - Entrena las 3 semillas de un grupo, una detrás de otra (Windows, Linux y Mac).

Sustituye a los antiguos entrenar_*.bat. Cada semilla se entrena con
    python agent_cnn.py <perfil> --train
usando el mismo Python con el que se lanza este script (no hace falta activar el entorno virtual).

Uso:
    python entrenar.py --grupo cnn          igual_cnn_s1..s3   (mejor con tarjeta NVIDIA)
    python entrenar.py --grupo ram          igual_ram_s1..s3   (sirve sin tarjeta gráfica)
    python entrenar.py --grupo ram_propia   propia_ram_s1..s3  (en el procesador)
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

CARPETA = Path(__file__).resolve().parent

# grupo -> prefijo de los perfiles en hyperparameters.yml
GRUPOS = {
    "cnn": "igual_cnn",
    "ram": "igual_ram",
    "ram_propia": "propia_ram",
}
SEMILLAS = (1, 2, 3)


def perfiles_de(grupo):
    return [f"{GRUPOS[grupo]}_s{s}" for s in SEMILLAS]


def entorno_de(grupo):
    entorno = os.environ.copy()
    if grupo == "ram_propia":
        # Para esta red pequeña el procesador es más rápido que la tarjeta gráfica
        entorno["CUDA_VISIBLE_DEVICES"] = "-1"
    return entorno


def main():
    parser = argparse.ArgumentParser(description="Entrenar las 3 semillas de un grupo, una detrás de otra")
    parser.add_argument("--grupo", required=True, choices=sorted(GRUPOS),
                        help="cnn = igual_cnn, ram = igual_ram, ram_propia = propia_ram")
    args = parser.parse_args()

    for perfil in perfiles_de(args.grupo):
        print(f"\n=== Entrenando {perfil} ===", flush=True)
        proceso = subprocess.run([sys.executable, "agent_cnn.py", perfil, "--train"],
                                 cwd=CARPETA, env=entorno_de(args.grupo))
        if proceso.returncode != 0:
            sys.exit(f"El entrenamiento de {perfil} ha fallado (código {proceso.returncode}). "
                     f"Para seguir donde se quedó: python agent_cnn.py {perfil} --train --continuar")

    print("\nTerminado.")


if __name__ == "__main__":
    main()
