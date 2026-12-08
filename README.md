**Español** · [English](README.en.md)

# ¿Píxeles o memoria? DQN en Ms. Pac-Man: RAM frente a CNN

[![Tests](https://github.com/generivera151-dot/dqn-mspacman-ram-vs-cnn/actions/workflows/tests.yml/badge.svg)](https://github.com/generivera151-dot/dqn-mspacman-ram-vs-cnn/actions/workflows/tests.yml)

<p align="center">
  <img src="resultados/ram_vs_cnn.gif" width="640" alt="El agente de RAM y el de CNN juegan la misma partida, lado a lado">
  <br><em>La misma partida, dos agentes: RAM (izquierda) frente a CNN (derecha), al doble de velocidad.</em>
</p>

Experimento controlado de aprendizaje por refuerzo profundo: dos agentes DQN aprenden a jugar
a **Ms. Pac-Man** (Atari 2600). Uno observa los **128 bytes de la RAM** del juego y el otro
**la pantalla**, mediante una red convolucional (CNN).

**Resultado:** con el mismo algoritmo, el mismo presupuesto y el mismo procedimiento de
selección, el agente que mira la pantalla obtiene **2.621 puntos** de media, frente a
**1.780–1.912** de los agentes de RAM: alrededor de un **40 % más**. Las tres semillas de la
CNN superan a las seis de RAM.

![Curvas de aprendizaje y prueba final](resultados/figura_tesis.png)

## Resultados

Prueba final: 100 partidas nuevas por modelo, sin exploración. Media ± error típico entre 3
semillas de entrenamiento independientes.

| Grupo | Observación | Configuración | Prueba final |
|---|---|---|---|
| **CNN · config. común** | 4 imágenes de 84×84 en gris | Común | **2.620,9 ± 189,2** |
| RAM · config. propia | 128 bytes de RAM | Propia | 1.911,6 ± 75,1 |
| RAM · config. común | 128 bytes de RAM | Común | 1.779,6 ± 132,5 |
| Agente aleatorio | — | — | 245,1 |

- **CNN frente a RAM (config. común):** +841 puntos, t de Welch = 3,64, p = 0,026, d de Cohen ≈ 3.
- **CNN frente a RAM (config. propia):** +709 puntos, p = 0,049.
- **RAM propia frente a RAM común:** +132 puntos, p = 0,45, sin diferencia demostrable.

Conclusión: la **representación de entrada** pesa mucho más que la configuración de
entrenamiento.

<p align="center">
  <img src="resultados/aprendizaje_cnn.gif" width="360" alt="El agente CNN juega la misma partida en distintos momentos del entrenamiento">
  <br><em>Cómo aprende la CNN (igual_cnn_s1): la misma partida tras 0,25 M, 1 M, 3 M y 3,75 M pasos de entrenamiento.</em>
</p>

## Diseño experimental

Cada agente se define por dos cosas que se pueden cambiar por separado: **lo que observa**
(la RAM o la pantalla, con la red que la procesa) y **la configuración** con la que se entrena,
es decir, sus hiperparámetros. El nombre de cada grupo dice las dos:
*RAM · config. común* significa "observa la RAM y se entrena con la configuración común".

### Los tres grupos

| Grupo | Observa | Red | Configuración | Perfiles | Sirve para medir |
|---|---|---|---|---|---|
| RAM · config. común | 128 bytes de la RAM | Densa, 512 unidades (`dqn.py`) | Común | `igual_ram_s1…s3` | Referencia |
| RAM · config. propia | 128 bytes de la RAM | Densa, 512 unidades (`dqn.py`) | Propia | `propia_ram_s1…s3` | El efecto de la **configuración** |
| CNN · config. común | 4 imágenes de 84×84 en gris | Convolucional (DeepMind, Nature 2015) | Común | `igual_cnn_s1…s3` | El efecto de **lo que observa** |

- **RAM común frente a CNN común:** misma configuración, distinta observación.
- **RAM común frente a RAM propia:** misma observación, distinta configuración. Responde a la
  objeción de que la RAM pudiera perder por recibir una configuración pensada para la CNN.

### Las dos configuraciones

- **Propia:** la del primer agente de Ms. Pac-Man del proyecto, adaptada de un ejercicio previo
  con CartPole. Fue la base de todos los experimentos exploratorios con RAM (no incluidos en
  este repositorio). Se llama "propia" porque es la que el agente de RAM tenía originalmente.
- **Común:** la configuración habitual de DQN para Atari con imágenes, preparada para la CNN.
  Equivale a la propia más tres mejoras (perder una vida cuenta como final, Double DQN y
  pérdida Huber) y otros ajustes propios del trabajo con imágenes. Se llama "común" porque en
  este experimento la comparten la CNN y un grupo de RAM.

| Ajuste | Qué significa | Propia | Común |
|---|---|---|---|
| Exploración ε | Proporción de acciones al azar; empieza en 1 y baja hasta 0,05 | × 0,995 al final de cada partida (llega a 0,05 en unas 600 partidas) | En línea recta durante el primer millón de pasos |
| Red objetivo | Copia fija de la red usada como referencia estable | Se sincroniza cada 1.000 pasos | Cada 10.000 pasos |
| Pérdida | Fórmula con la que la red mide su error | MSE (error al cuadrado) | Huber, con recorte del gradiente en 10 |
| Double DQN | Corrige la tendencia a sobreestimar el valor de las acciones | No | Sí |
| Perder una vida | Si cuenta como final del episodio para aprender | No | Sí |
| Inicio del aprendizaje | Pasos jugados solo para llenar la memoria | 10.000 | 50.000 |

Idéntico en las dos: memoria de 100.000 transiciones, lotes de 32, tasa de aprendizaje 0,0001
(Adam), γ = 0,99, una actualización cada 4 pasos, recompensas recortadas a su signo y capa oculta
de 512 unidades.

### Entrenamiento y evaluación

- **9 entrenamientos:** 3 grupos × 3 semillas, cada uno de **5 M pasos** (20 M fotogramas),
  con el mismo código (`agent_cnn.py`) y un checkpoint cada 250.000 pasos (20 por entrenamiento).
- **Evaluación en tres fases con partidas distintas**, para evitar la "maldición del ganador":
  1. **Examen** (semillas 1000–1029): los 20 checkpoints de cada entrenamiento.
  2. **Validación** (semillas 2000–2099): los 3 mejores; se elige uno por semilla.
  3. **Prueba final** (semillas 3000–3099): solo el elegido. Es la cifra que se informa.

## Cómo reproducirlo

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

Con tarjeta NVIDIA, instala PyTorch con CUDA siguiendo [pytorch.org](https://pytorch.org/get-started/locally/).

| Paso | Comando |
|---|---|
| Entrenar las 3 semillas de cada grupo | `python entrenar.py --grupo cnn`, `--grupo ram`, `--grupo ram_propia` |
| Examen, validación y prueba final | `python comparacion_final.py` |
| Figura final | `python figura_tesis.py` |
| Vídeo de cómo aprende un agente | `python grabar_aprendizaje.py progreso igual_cnn_s1` |
| Vídeo RAM frente a CNN, misma partida | `python grabar_aprendizaje.py comparar igual_ram_s1 igual_cnn_s1` |
| Evaluar un modelo suelto | `python evaluar.py <perfil> --modelo <ruta.pt>` |
| Tests (no entrenan nada; necesitan `pip install -r requirements-dev.txt`) | `pytest` |

Todos los hiperparámetros están en `hyperparameters.yml` (perfiles `igual_*` y `propia_*`).
Los checkpoints, registros y vídeos se guardan en `runs/`, que no se sube al repositorio
porque pesa varios GB. En
`resultados/` están la figura (PNG y PDF) y los CSV con todas las evaluaciones:
`comparacion_cache.csv` (cada examen, validación y prueba) y `comparacion_final.csv`
(el checkpoint elegido de cada semilla). Con ellos se pueden revisar las cifras y
regenerar la figura sin entrenar nada.

## Estructura del repositorio

| Archivo | Para qué sirve |
|---|---|
| `agent_cnn.py` | El agente DQN: entrena y juega, con RAM o con píxeles según el perfil. |
| `dqn.py` | La red densa que usan los agentes de RAM. |
| `hyperparameters.yml` | Los 9 perfiles del experimento (`igual_ram_s*`, `igual_cnn_s*`, `propia_ram_s*`). |
| `entrenar.py` | Entrena las 3 semillas de un grupo, una detrás de otra (Windows, Linux y Mac). |
| `comparacion_final.py` | Examen, validación y prueba final de todos los checkpoints, y comparación entre grupos. |
| `evaluar.py` | Evalúa un modelo suelto con las mismas partidas. |
| `figura_tesis.py` | Genera la figura de resultados a partir de los CSV. |
| `grabar_aprendizaje.py` | Vídeos: cómo aprende un agente y RAM frente a CNN en la misma partida. |
| `prueba_entorno.py` | Comprueba que el juego funciona (una partida al azar). |
| `resultados/` | Figura final (PNG y PDF), los CSV con todas las evaluaciones y los GIF de las partidas. |
| `tests/` | Tests ligeros con pytest: perfiles, redes, figura y que el entorno sea idéntico al entrenar y al evaluar. |

## Limitaciones y trabajo futuro

- 3 semillas por grupo: el efecto es grande y consistente, pero limita la significación formal.
- 5 M pasos es un presupuesto corto; las curvas de la CNN todavía subían.
- Un solo juego.
- Pendiente: extensiones de DQN (retornos a n pasos, red *dueling*, repetición priorizada),
  recompensa escalada en lugar de recortada, más semillas y otros juegos.

## Tecnologías

Python · PyTorch · Gymnasium · ALE (Arcade Learning Environment) · NumPy · Matplotlib · OpenCV

## Autora

**Génesis Rivera Rosales**. Proyecto de aprendizaje por refuerzo del programa de Data Engineering & IA.

## Licencia

MIT
