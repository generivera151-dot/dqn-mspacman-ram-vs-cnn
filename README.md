# ¿Píxeles o memoria? DQN en Ms. Pac-Man: RAM frente a CNN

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

## Diseño experimental

- **9 entrenamientos:** 3 grupos × 3 semillas, cada uno de **5 M pasos** (20 M fotogramas),
  con el mismo código (`agent_cnn.py`).
- **Lo único que cambia entre RAM y CNN** es la observación y la red que la procesa: una red
  densa para la RAM y la CNN de DeepMind (Nature, 2015) para los píxeles. Memoria de repetición,
  exploración, Double DQN, pérdida Huber, etc. son idénticos.
- **Un tercer grupo** usa la RAM con su configuración original, para separar el efecto de la
  **entrada** del de la **configuración**.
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
| Entrenar las 3 semillas de cada grupo | `entrenar_cnn.bat`, `entrenar_ram.bat`, `entrenar_ram_propia.bat` |
| Examen, validación y prueba final | `python comparacion_final.py` |
| Figura final | `python figura_tesis.py` |
| Vídeo de cómo aprende un agente | `python grabar_aprendizaje.py progreso igual_cnn_s1` |
| Vídeo RAM frente a CNN, misma partida | `python grabar_aprendizaje.py comparar igual_ram_s1 igual_cnn_s1` |
| Evaluar un modelo suelto | `python evaluar.py <perfil> --modelo <ruta.pt>` |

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
| `entrenar_*.bat` | Lanzadores de Windows: entrenan las 3 semillas de un grupo, una detrás de otra. |
| `comparacion_final.py` | Examen, validación y prueba final de todos los checkpoints, y comparación entre grupos. |
| `evaluar.py` | Evalúa un modelo suelto con las mismas partidas. |
| `figura_tesis.py` | Genera la figura de resultados a partir de los CSV. |
| `grabar_aprendizaje.py` | Vídeos: cómo aprende un agente y RAM frente a CNN en la misma partida. |
| `prueba_entorno.py` | Comprueba que el juego funciona (una partida al azar). |
| `resultados/` | Figura final (PNG y PDF) y los CSV con todas las evaluaciones. |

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
