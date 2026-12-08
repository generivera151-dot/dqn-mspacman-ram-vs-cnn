[Español](README.md) · **English**

# Pixels or memory? DQN on Ms. Pac-Man: RAM vs CNN

[![Tests](https://github.com/generivera151-dot/dqn-mspacman-ram-vs-cnn/actions/workflows/tests.yml/badge.svg)](https://github.com/generivera151-dot/dqn-mspacman-ram-vs-cnn/actions/workflows/tests.yml)

<p align="center">
  <img src="resultados/ram_vs_cnn.gif" width="640" alt="The RAM agent and the CNN agent play the same game side by side">
  <br><em>Same game, two agents: RAM (left) vs CNN (right), at double speed.</em>
</p>

A controlled deep reinforcement learning experiment: two DQN agents learn to play
**Ms. Pac-Man** (Atari 2600). One observes the game's **128 bytes of RAM** and the other
**the screen**, through a convolutional neural network (CNN).

**Result:** with the same algorithm, the same budget and the same selection procedure, the
agent that looks at the screen scores **2,621 points** on average, against **1,780–1,912** for the
RAM agents: about **40% more**. All three CNN seeds beat all six RAM seeds.

![Learning curves and final test](resultados/figura_tesis.png)

## Results

Final test: 100 new games per model, without exploration. Mean ± standard error across 3
independent training seeds.

| Group | Observation | Configuration | Final test |
|---|---|---|---|
| **CNN · common config.** | 4 grayscale 84×84 frames | Common | **2,620.9 ± 189.2** |
| RAM · original config. | 128 bytes of RAM | Original | 1,911.6 ± 75.1 |
| RAM · common config. | 128 bytes of RAM | Common | 1,779.6 ± 132.5 |
| Random agent | — | — | 245.1 |

- **CNN vs RAM (common config.):** +841 points, Welch's t = 3.64, p = 0.026, Cohen's d ≈ 3.
- **CNN vs RAM (original config.):** +709 points, p = 0.049.
- **RAM original vs RAM common:** +132 points, p = 0.45, no demonstrable difference.

Conclusion: the **input representation** matters much more than the training configuration.

<p align="center">
  <img src="resultados/aprendizaje_cnn.gif" width="360" alt="The CNN agent plays the same game at different points in training">
  <br><em>How the CNN learns (igual_cnn_s1): the same game after 0.25 M, 1 M, 3 M and 3.75 M training steps.</em>
</p>

## Experimental design

Each agent is defined by two things that can be changed independently: **what it observes**
(the RAM or the screen, with the network that processes it) and **the configuration** it is
trained with, that is, its hyperparameters. Each group's name states both:
*RAM · common config.* means "observes the RAM and is trained with the common configuration".

### The three groups

| Group | Observes | Network | Configuration | Profiles | Measures |
|---|---|---|---|---|---|
| RAM · common config. | 128 bytes of RAM | Dense, 512 units (`dqn.py`) | Common | `igual_ram_s1…s3` | Baseline |
| RAM · original config. | 128 bytes of RAM | Dense, 512 units (`dqn.py`) | Original | `propia_ram_s1…s3` | The effect of the **configuration** |
| CNN · common config. | 4 grayscale 84×84 frames | Convolutional (DeepMind, Nature 2015) | Common | `igual_cnn_s1…s3` | The effect of **what it observes** |

- **RAM common vs CNN common:** same configuration, different observation.
- **RAM common vs RAM original:** same observation, different configuration. Answers the objection
  that the RAM agent might lose because it was given a configuration designed for the CNN.

### The two configurations

- **Original:** the one used by the project's first Ms. Pac-Man agent, adapted from an earlier
  CartPole exercise. It was the basis for all the exploratory RAM experiments (not included in
  this repository). It is called "original" because it is the one the RAM agent originally had.
- **Common:** the usual DQN configuration for Atari with images, prepared for the CNN. It is
  the original configuration plus three improvements (losing a life counts as the end, Double
  DQN and Huber loss) and other adjustments typical of working with images. It is called
  "common" because in this experiment it is shared by the CNN and one RAM group.

| Setting | What it means | Original | Common |
|---|---|---|---|
| Exploration ε | Share of random actions; starts at 1 and goes down to 0.05 | × 0.995 at the end of each game (reaches 0.05 after about 600 games) | Linearly over the first million steps |
| Target network | Frozen copy of the network used as a stable reference | Synced every 1,000 steps | Every 10,000 steps |
| Loss | Formula the network uses to measure its error | MSE (squared error) | Huber, with gradient clipping at 10 |
| Double DQN | Corrects the tendency to overestimate the value of actions | No | Yes |
| Losing a life | Whether it counts as the end of the episode for learning | No | Yes |
| Learning start | Steps played only to fill the memory | 10,000 | 50,000 |

Identical in both: memory of 100,000 transitions, batches of 32, learning rate 0.0001 (Adam),
γ = 0.99, one update every 4 steps, rewards clipped to their sign and a hidden layer of 512 units.

### Training and evaluation

- **9 training runs:** 3 groups × 3 seeds, each of **5 M steps** (20 M frames), with the same
  code (`agent_cnn.py`) and a checkpoint every 250,000 steps (20 per run).
- **Three-phase evaluation with different games**, to avoid the "winner's curse":
  1. **Screening** (seeds 1000–1029): the 20 checkpoints of each run.
  2. **Validation** (seeds 2000–2099): the top 3; one is chosen per seed.
  3. **Final test** (seeds 3000–3099): only the chosen one. This is the reported score.

## How to reproduce it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

With an NVIDIA card, install PyTorch with CUDA following [pytorch.org](https://pytorch.org/get-started/locally/).

| Step | Command |
|---|---|
| Train the 3 seeds of each group | `python entrenar.py --grupo cnn`, `--grupo ram`, `--grupo ram_propia` |
| Screening, validation and final test | `python comparacion_final.py` |
| Final figure | `python figura_tesis.py` |
| Video of how an agent learns | `python grabar_aprendizaje.py progreso igual_cnn_s1` |
| Video of RAM vs CNN, same game | `python grabar_aprendizaje.py comparar igual_ram_s1 igual_cnn_s1` |
| Evaluate a single model | `python evaluar.py <perfil> --modelo <ruta.pt>` |
| Tests (they train nothing; they need `pip install -r requirements-dev.txt`) | `pytest` |

All hyperparameters are in `hyperparameters.yml` (profiles `igual_*` and `propia_*`).
Checkpoints, logs and videos are saved in `runs/`, which is not uploaded to the repository
because it takes several GB. `resultados/` holds the figure (PNG and PDF) and the CSVs with all
the evaluations: `comparacion_cache.csv` (every screening, validation and test) and
`comparacion_final.csv` (the chosen checkpoint of each seed). With them you can check the
numbers and regenerate the plot without training anything.

## Repository structure

| File | Purpose |
|---|---|
| `agent_cnn.py` | The DQN agent: trains and plays, with RAM or pixels depending on the profile. |
| `dqn.py` | The dense network used by the RAM agents. |
| `hyperparameters.yml` | The experiment's 9 profiles (`igual_ram_s*`, `igual_cnn_s*`, `propia_ram_s*`). |
| `entrenar.py` | Trains the 3 seeds of a group, one after another (Windows, Linux and Mac). |
| `comparacion_final.py` | Screening, validation and final test of all checkpoints, and comparison between groups. |
| `evaluar.py` | Evaluates a single model on the same games. |
| `figura_tesis.py` | Generates the results figure from the CSVs. |
| `grabar_aprendizaje.py` | Videos: how an agent learns, and RAM vs CNN on the same game. |
| `prueba_entorno.py` | Checks that the game works (one random game). |
| `resultados/` | Final figure (PNG and PDF), the CSVs with all the evaluations and the gameplay GIFs. |
| `tests/` | Lightweight pytest tests: profiles, networks, figure, and that the environment is identical in training and evaluation. |

## Limitations and future work

- 3 seeds per group: the effect is large and consistent, but it limits formal significance.
- 5 M steps is a short budget; the CNN curves were still rising.
- A single game.
- Pending: DQN extensions (n-step returns, *dueling* network, prioritized replay), scaled
  instead of clipped rewards, more seeds and other games.

## Technologies

Python · PyTorch · Gymnasium · ALE (Arcade Learning Environment) · NumPy · Matplotlib · OpenCV

## Author

**Génesis Rivera Rosales**. Reinforcement learning project from the Data Engineering & AI program.

## License

MIT
