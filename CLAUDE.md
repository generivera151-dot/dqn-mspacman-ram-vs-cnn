# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A controlled deep-RL experiment: DQN agents playing Ms. Pac-Man (`ALE/MsPacman-v5`) from the 128-byte **RAM** (dense net) versus the **screen** (DeepMind Nature-2015 CNN). The results are final and published in `README.md`: CNN 2,621 vs RAM 1,780–1,912 points on the final test. Code, comments, logs, CLI flags and the README are all in **Spanish**. Keep that language when editing them.

## Commands

There is no build or lint step. These are standalone Python scripts, run from the repo root because every path is relative (`hyperparameters.yml`, `runs/`). The local venv lives outside OneDrive, at `C:\venvs\dqn-mspacman`.

```bash
pip install -r requirements-dev.txt                   # requirements.txt + pytest
pytest                                                # ~1 min, trains nothing; CI runs it on every push (.github/workflows/tests.yml)
pytest tests/test_entorno.py -k igual_cnn_s1          # a single test
python entrenar.py --grupo {cnn,ram,ram_propia}       # train the 3 seeds of a group in sequence
python prueba_entorno.py                              # smoke test: one random game, rendered
python dqn.py                                         # smoke test: dense net shapes
python agent_cnn.py <perfil> --train [--continuar]    # train one profile (5M steps; resume with --continuar)
python agent_cnn.py <perfil> [--modelo X.pt] [--video --partidas N]   # watch / record a model
python evaluar.py <perfil> --modelo <ruta.pt> [--semilla-inicial 3000 --partidas 100]
python comparacion_final.py                           # exam → validation → final test for all igual_/propia_ profiles
python figura_tesis.py                                # regenerate the figure from CSVs (no training needed)
python grabar_aprendizaje.py progreso igual_cnn_s1
python grabar_aprendizaje.py comparar igual_ram_s1 igual_cnn_s1
```

`entrenar.py` launches `agent_cnn.py` with the same Python interpreter. For `ram_propia` it sets `CUDA_VISIBLE_DEVICES=-1`, because CPU is faster for the small RAM net. Documentation is bilingual: `README.md` (Spanish) and `README.en.md` (English), linked to each other at the top. Keep them in sync.

## Architecture

- **One training code path for both observations.** `agent_cnn.py` (`AgentCNN`) trains RAM and pixel agents alike. The profile key `observacion: ram|pixeles` picks the env and the network: `dqn.DQN` for RAM, `CNN_DQN` for pixels with `AtariPreprocessing` and `FrameStackObservation`. This shared path is the experiment's fairness guarantee. Don't fork training logic per observation type.
- **Profiles in `hyperparameters.yml`** are the experiment's design: 9 profiles = 3 groups (`igual_ram_s*`, `igual_cnn_s*`, `propia_ram_s*`) × seeds 1–3. Profiles in a group differ only by `seed`. The two configs differ in ε schedule, sync rate, loss, Double DQN, life-loss-terminal and `learning_starts`. ε decays per step if `epsilon_decay_steps` is set, otherwise per episode with `epsilon_decay`. Many keys have defaults in `AgentCNN.__init__` (`hp.get(...)`), so a missing key isn't an error.
- **The env setup is duplicated.** `evaluar.py` and `comparacion_final.py` (`crear_entorno`, `jugar`) rebuild the env wrappers and the input scaling on their own instead of importing them from `agent_cnn.py`. Any change to preprocessing must be mirrored in all three files, or the evaluations stop matching training. Note that their `state_scale` default is 1.0 against 255 in the agent, and `noop_max` is hardcoded to 0 against a default of 30: the profiles set both explicitly. `tests/test_entorno.py` guards this. It pulls the exact env and scaling code out of the two evaluation scripts with `ast` (they run everything at import, so they can't be imported) and compares wrappers, observations and network input across all three scripts for every profile.
- **Three-phase evaluation** (`comparacion_final.py`) uses disjoint game seeds to avoid winner's-curse selection bias:
  1. Exam, seeds 1000–1029: every `paso*.pt` checkpoint.
  2. Validation, seeds 2000–2099: the top 3.
  3. Final test, seeds 3000–3099: the chosen checkpoint only.

  Results are cached in `runs/comparacion_cache.csv` (`;`-delimited), keyed by a SHA-1 of the model weights (`huella`) plus the seed and game count, so a re-run only plays new games. The Welch t-test and permutation stats are implemented by hand, without scipy.
- **Outputs:** `runs/` (gitignored, several GB) holds checkpoints (`<perfil>_checkpoints/paso%08d.pt`), logs, resumable state (`<perfil>_estado.pt`), videos and the comparison CSVs. `resultados/` is the committed copy of the final CSVs and figure. `figura_tesis.py` reads `runs/` if it has `comparacion_final.csv`, otherwise `resultados/`. `grabar_aprendizaje.py` takes the chosen checkpoints from `runs/comparacion_final.csv`.
