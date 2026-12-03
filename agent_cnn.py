"""
agent_cnn.py - DQN con red convolucional (CNN) que aprende de los PIXELES de la pantalla.

Tambien puede entrenar con la RAM (perfil con  observacion: ram ). Asi RAM y CNN se
entrenan con EXACTAMENTE el mismo codigo (misma memoria, misma exploracion, Double DQN,
Huber...) y lo unico que cambia es lo que ve el agente y la red que lo procesa:
  - observacion: ram      -> los 128 numeros de la RAM y la red densa de dqn.py
  - observacion: pixeles  -> 4 imagenes de 84x84 y la red convolucional (por defecto)

Con observacion: pixeles, el agente "mira" la pantalla como lo haria una persona:
  - Cada imagen se pasa a gris y se reduce a 84x84 pixeles.
  - Se apilan las 4 ultimas imagenes, para que la red vea el MOVIMIENTO
    (con una sola foto no sabria hacia donde van los fantasmas).
  - Una red convolucional (la de DeepMind, Nature 2015) convierte esas
    4 imagenes en el valor de cada una de las 9 acciones.

Uso:
  python agent_cnn.py igual_cnn_s1 --train              entrenar desde cero
  python agent_cnn.py igual_cnn_s1 --train --continuar  seguir donde se dejo
  python agent_cnn.py igual_cnn_s1                      ver jugar al mejor modelo
  python agent_cnn.py igual_cnn_s1 --modelo runs/igual_cnn_s1_checkpoints/paso03750000.pt
  python agent_cnn.py igual_cnn_s1 --video --partidas 3  guardar 3 partidas como .mp4 en runs/videos/

Los archivos se guardan en runs/ con el nombre del perfil.
"""
import argparse
import itertools
import os
import random
import shutil
import time
from datetime import datetime

import gymnasium as gym
import ale_py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import yaml

from dqn import DQN

gym.register_envs(ale_py)
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    torch.backends.cudnn.benchmark = True   # elige los algoritmos mas rapidos para la tarjeta


# ---------------------------------------------------------------------------
# La red: 3 capas convolucionales (ven la imagen) + 2 capas densas (deciden)
# ---------------------------------------------------------------------------
class CNN_DQN(nn.Module):
    def __init__(self, num_actions, in_channels=4, hidden_dim=512):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), nn.ReLU(),   # 84x84 -> 20x20
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),            # 20x20 -> 9x9
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),            # 9x9   -> 7x7
            nn.Flatten(),
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 7 * 7, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x):
        # Las imagenes llegan como enteros 0-255; aqui (ya en la GPU) se pasan a 0-1
        x = x.float() / 255.0
        return self.fc(self.conv(x))


# ---------------------------------------------------------------------------
# Memoria de repeticion: guarda las jugadas en la RAM normal (no en la GPU)
# y como enteros de 0-255 (uint8), que ocupan 4 veces menos que decimales.
# ---------------------------------------------------------------------------
class ReplayMemoryCNN:
    def __init__(self, capacidad, forma_estado):
        self.capacidad = capacidad
        self.states = np.zeros((capacidad, *forma_estado), dtype=np.uint8)
        self.new_states = np.zeros((capacidad, *forma_estado), dtype=np.uint8)
        self.actions = np.zeros(capacidad, dtype=np.int64)
        self.rewards = np.zeros(capacidad, dtype=np.float32)
        self.terminations = np.zeros(capacidad, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def append(self, state, action, reward, new_state, terminated):
        self.states[self.pos] = state
        self.new_states[self.pos] = new_state
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.terminations[self.pos] = terminated
        self.pos = (self.pos + 1) % self.capacidad      # cuando se llena, sobrescribe lo mas viejo
        self.size = min(self.size + 1, self.capacidad)

    def sample(self, n):
        idx = np.random.randint(0, self.size, size=n)
        return (torch.from_numpy(self.states[idx]).to(device),
                torch.from_numpy(self.actions[idx]).to(device),
                torch.from_numpy(self.rewards[idx]).to(device),
                torch.from_numpy(self.new_states[idx]).to(device),
                torch.from_numpy(self.terminations[idx]).to(device))

    def __len__(self):
        return self.size


class AgentCNN:
    def __init__(self, hyperparameter_set):
        self.perfil = hyperparameter_set
        with open("hyperparameters.yml", "r", encoding="utf-8") as file:
            all_sets = yaml.safe_load(file)
            hp = all_sets[hyperparameter_set]
        self.hp = hp

        self.env_id = hp["env_id"]
        self.env_make_params = hp.get("env_make_params", {})
        self.es_ram = hp.get("observacion", "pixeles") == "ram"
        self.state_scale = hp.get("state_scale", 255)          # solo RAM
        self.frame_skip = hp.get("frame_skip", 4)
        self.frame_stack = hp.get("frame_stack", 4)
        self.noop_max = hp.get("noop_max", 30)                 # solo pixeles

        self.replay_memory_size = hp["replay_memory_size"]
        self.mini_batch_size = hp["mini_batch_size"]
        self.epsilon_init = hp["epsilon_init"]
        self.epsilon_min = hp["epsilon_min"]
        # Exploracion: o baja en linea recta por PASOS (epsilon_decay_steps), o se multiplica
        # por epsilon_decay al final de cada PARTIDA
        self.epsilon_decay_steps = hp.get("epsilon_decay_steps")
        self.epsilon_decay = hp.get("epsilon_decay")
        if not self.epsilon_decay_steps and not self.epsilon_decay:
            raise ValueError("El perfil necesita epsilon_decay_steps (por pasos) o epsilon_decay (por partida)")
        self.epsilon_por_partida = not self.epsilon_decay_steps
        self.eps_partida = self.epsilon_init
        self.hidden_dim = hp.get("hidden_dim", 512)
        self.network_sync_rate = hp["network_sync_rate"]       # en pasos
        self.learning_rate_a = hp["learning_rate_a"]
        self.discount_factor_g = hp["discount_factor_g"]
        self.train_every_steps = hp.get("train_every_steps", 4)
        self.learning_starts = hp.get("learning_starts", 50000)
        self.reward_clip = hp.get("reward_clip", True)
        self.life_loss_terminal = hp.get("life_loss_terminal", False)
        self.double_dqn = hp.get("double_dqn", False)
        self.grad_clip = hp.get("grad_clip")
        self.checkpoint_every = hp.get("checkpoint_every", 100)              # en partidas
        self.checkpoint_every_steps = hp.get("checkpoint_every_steps")      # en pasos (si se da, manda este)
        self.stop_on_media = hp.get("stop_on_media")
        self.max_steps = hp.get("max_steps")
        self.seed = hp.get("seed")

        if hp.get("loss", "huber") == "huber":
            self.loss_fn = nn.SmoothL1Loss()
        else:
            self.loss_fn = nn.MSELoss()
        self.optimizer = None

        os.makedirs("runs", exist_ok=True)
        self.model_file = os.path.join("runs", f"{hyperparameter_set}.pt")
        self.checkpoint_dir = os.path.join("runs", f"{hyperparameter_set}_checkpoints")
        self.log_file = os.path.join("runs", f"{hyperparameter_set}.log")
        self.graph_file = os.path.join("runs", f"{hyperparameter_set}.png")
        self.state_file = os.path.join("runs", f"{hyperparameter_set}_estado.pt")

    # ------------------------------------------------------------------
    def log(self, mensaje):
        linea = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {mensaje}"
        print(linea)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(linea + "\n")

    def crear_entorno(self, render=False):
        # frameskip=1 en el juego: el salto de imagenes lo hace AtariPreprocessing
        # render puede ser False, True (ventana) o "video" (guardar imagenes para un .mp4)
        if render == "video":
            modo = "rgb_array"
        else:
            modo = "human" if render else None
        if self.es_ram:
            # RAM: el juego ya repite cada accion 4 fotogramas (ALE v5), igual que evaluar.py
            return gym.make(self.env_id, render_mode=modo, **self.env_make_params)
        env = gym.make(self.env_id,
                       render_mode=modo,
                       frameskip=1,
                       **self.env_make_params)
        env = gym.wrappers.AtariPreprocessing(env,
                                              frame_skip=self.frame_skip,
                                              screen_size=84,
                                              grayscale_obs=True,
                                              noop_max=self.noop_max)
        env = gym.wrappers.FrameStackObservation(env, stack_size=self.frame_stack)
        return env

    def crear_red(self, forma_estado, num_actions):
        if self.es_ram:
            return DQN(forma_estado[0], num_actions, self.hidden_dim)       # red densa de dqn.py
        return CNN_DQN(num_actions, self.frame_stack, self.hidden_dim)

    def preparar(self, x):
        """Entrada de la red. Pixeles: la CNN ya divide entre 255 por dentro. RAM: aqui."""
        if self.es_ram:
            return x.float() / self.state_scale
        return x

    def epsilon_en(self, pasos):
        if self.epsilon_por_partida:
            return self.eps_partida
        # Baja en linea recta de epsilon_init a epsilon_min durante epsilon_decay_steps pasos
        fraccion = min(1.0, pasos / self.epsilon_decay_steps)
        return self.epsilon_init + fraccion * (self.epsilon_min - self.epsilon_init)

    def save_graph(self, rewards_per_episode, epsilon_history):
        if not rewards_per_episode:
            return
        r = np.array(rewards_per_episode)
        medias = [r[max(0, i - 99):i + 1].mean() for i in range(len(r))]

        fig = plt.figure(figsize=(11, 4))
        plt.subplot(1, 2, 1)
        plt.plot(r, alpha=0.25, label="Recompensa por episodio")
        plt.plot(medias, linewidth=2, label="Media de 100 episodios")
        plt.xlabel("Episodio")
        plt.ylabel("Recompensa")
        plt.legend()
        plt.title(f"¿Aprende el agente? ({'RAM' if self.es_ram else 'CNN, píxeles'})")

        plt.subplot(1, 2, 2)
        plt.plot(epsilon_history)
        plt.xlabel("Episodio")
        plt.ylabel("ε")
        plt.title("Exploración (ε)")
        plt.tight_layout()

        tmp = self.graph_file.replace(".png", "_tmp.png")
        try:
            fig.savefig(tmp)
            os.replace(tmp, self.graph_file)
        except OSError as e:
            print(f"Aviso: no se pudo actualizar la gráfica ({e}). ¿La tienes abierta?")
        finally:
            plt.close(fig)

    def guardar_estado(self, policy_dqn, target_dqn, estado):
        datos = {"policy": policy_dqn.state_dict(),
                 "target": target_dqn.state_dict(),
                 "optimizer": self.optimizer.state_dict(),
                 **estado}
        tmp = self.state_file + ".tmp"
        torch.save(datos, tmp)
        os.replace(tmp, self.state_file)

    # ------------------------------------------------------------------
    def run(self, is_training=True, render=False, continuar=False, partidas=None):
        if self.seed is not None:
            random.seed(self.seed)
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)

        env = self.crear_entorno(render)
        if self.seed is not None:
            env.action_space.seed(self.seed)

        forma_estado = env.observation_space.shape          # (4, 84, 84)
        num_actions = env.action_space.n

        policy_dqn = self.crear_red(forma_estado, num_actions).to(device)

        rewards_per_episode = []
        epsilon_history = []
        start_episode = 0
        total_steps = 0
        best_media = -float("inf")

        if is_training:
            memory = ReplayMemoryCNN(self.replay_memory_size, forma_estado)
            target_dqn = self.crear_red(forma_estado, num_actions).to(device)
            target_dqn.load_state_dict(policy_dqn.state_dict())
            self.optimizer = torch.optim.Adam(policy_dqn.parameters(), lr=self.learning_rate_a)
            os.makedirs(self.checkpoint_dir, exist_ok=True)

            if os.path.exists(self.model_file):
                copia = self.model_file.replace(".pt", f"_backup_{datetime.now():%Y%m%d_%H%M%S}.pt")
                shutil.copy(self.model_file, copia)
                self.log(f"Copia de seguridad del mejor modelo: {copia}")

            if continuar and os.path.exists(self.state_file):
                datos = torch.load(self.state_file, map_location=device, weights_only=False)
                policy_dqn.load_state_dict(datos["policy"])
                target_dqn.load_state_dict(datos["target"])
                self.optimizer.load_state_dict(datos["optimizer"])
                start_episode = datos["episode"]
                total_steps = datos["total_steps"]
                best_media = datos["best_media"]
                rewards_per_episode = datos["rewards_per_episode"]
                epsilon_history = datos["epsilon_history"]
                self.eps_partida = datos.get("epsilon_partida", self.epsilon_init)
                # La memoria NO se guarda (ocuparia varios GB): se vuelve a llenar al continuar
                self.log(f"Continuando desde la partida {start_episode} "
                         f"(pasos: {total_steps}, ε = {self.epsilon_en(total_steps):.3f}). "
                         f"La memoria empieza vacía: {self.learning_starts} pasos de calentamiento.")
            elif continuar:
                self.log("No hay nada guardado: empiezo de cero")

            def estado_actual(siguiente_episodio):
                return {"episode": siguiente_episodio, "total_steps": total_steps,
                        "best_media": best_media,
                        "rewards_per_episode": rewards_per_episode,
                        "epsilon_history": epsilon_history,
                        "epsilon_partida": self.eps_partida}

            gb = 2 * self.replay_memory_size * int(np.prod(forma_estado)) / 1e9
            self.log(f"Observación: {'RAM (128 números, red densa)' if self.es_ram else 'píxeles (4×84×84, CNN)'}")
            self.log(f"Dispositivo: {device}"
                     + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
            self.log(f"Memoria de repetición: {self.replay_memory_size} jugadas ≈ {gb:.1f} GB de RAM")
            self.log(f"Configuración: {self.hp}")
            self.log("Empieza el entrenamiento")
        else:
            policy_dqn.load_state_dict(torch.load(self.model_file, map_location=device))
            policy_dqn.eval()

        episode = start_episode
        primera = True
        pasos_calentamiento = 0      # pasos dados desde que se arranco ESTA vez
        try:
            for episode in itertools.count(start_episode):
                semilla = self.seed if (primera and self.seed is not None) else None
                primera = False
                state, info = env.reset(seed=semilla)
                state = np.asarray(state, dtype=np.uint8)
                vidas = info.get("lives", 0)

                terminated = truncated = False
                episode_reward = 0.0
                pasos_inicio, t_inicio = total_steps, time.time()
                fotogramas = [env.render()] if render == "video" else None

                while not (terminated or truncated):
                    epsilon = self.epsilon_en(total_steps) if is_training else 0.0
                    if is_training and random.random() < epsilon:
                        action = env.action_space.sample()
                    else:
                        with torch.no_grad():
                            entrada = torch.from_numpy(state).unsqueeze(0).to(device)
                            action = int(policy_dqn(self.preparar(entrada)).argmax(dim=1).item())

                    new_state, reward, terminated, truncated, info = env.step(action)
                    new_state = np.asarray(new_state, dtype=np.uint8)
                    episode_reward += float(reward)

                    vida_perdida = info.get("lives", vidas) < vidas
                    vidas = info.get("lives", vidas)
                    fin_para_aprender = terminated or (self.life_loss_terminal and vida_perdida)

                    if is_training:
                        r = float(np.sign(reward)) if self.reward_clip else float(reward)
                        memory.append(state, action, r, new_state, fin_para_aprender)
                        total_steps += 1
                        pasos_calentamiento += 1

                        if (len(memory) >= self.learning_starts
                                and total_steps % self.train_every_steps == 0):
                            self.optimize(memory, policy_dqn, target_dqn)

                        if total_steps % self.network_sync_rate == 0:
                            target_dqn.load_state_dict(policy_dqn.state_dict())

                        if (self.checkpoint_every_steps
                                and total_steps % self.checkpoint_every_steps == 0):
                            ruta = os.path.join(self.checkpoint_dir, f"paso{total_steps:08d}.pt")
                            torch.save(policy_dqn.state_dict(), ruta)

                    state = new_state
                    if fotogramas is not None:
                        fotogramas.append(env.render())

                rewards_per_episode.append(episode_reward)
                ultimos = rewards_per_episode[-100:]
                media_100 = sum(ultimos) / len(ultimos)

                if is_training:
                    if self.epsilon_por_partida:
                        self.eps_partida = max(self.eps_partida * self.epsilon_decay, self.epsilon_min)
                    epsilon_history.append(self.epsilon_en(total_steps))
                    calentando = len(memory) < self.learning_starts

                    if (not calentando and len(rewards_per_episode) >= 100
                            and media_100 > best_media):
                        best_media = media_100
                        torch.save(policy_dqn.state_dict(), self.model_file)
                        self.log(f"Nuevo mejor modelo: media 100 = {media_100:.1f} (episodio {episode})")

                    if episode % self.checkpoint_every == 0:
                        if not self.checkpoint_every_steps:
                            ruta = os.path.join(self.checkpoint_dir, f"ep{episode:06d}.pt")
                            torch.save(policy_dqn.state_dict(), ruta)
                        self.guardar_estado(policy_dqn, target_dqn, estado_actual(episode + 1))

                    if episode % 100 == 0:
                        self.save_graph(rewards_per_episode, epsilon_history)

                    duracion = max(time.time() - t_inicio, 1e-6)
                    velocidad = (total_steps - pasos_inicio) / duracion
                    aviso = " | calentando memoria" if calentando else ""
                    print(f"Episodio {episode}: recompensa {episode_reward:.1f} | media 100: {media_100:.1f} "
                          f"| ε = {self.epsilon_en(total_steps):.3f} | pasos: {total_steps} "
                          f"| {velocidad:.0f} pasos/s{aviso}")

                    if (self.stop_on_media is not None and len(rewards_per_episode) >= 100
                            and media_100 >= self.stop_on_media):
                        self.save_graph(rewards_per_episode, epsilon_history)
                        self.guardar_estado(policy_dqn, target_dqn, estado_actual(episode + 1))
                        self.log(f"Objetivo alcanzado: media 100 = {media_100:.1f} en el episodio {episode}")
                        break

                    if self.max_steps is not None and total_steps >= self.max_steps:
                        self.save_graph(rewards_per_episode, epsilon_history)
                        self.guardar_estado(policy_dqn, target_dqn, estado_actual(episode + 1))
                        self.log(f"Presupuesto agotado: {total_steps} pasos. "
                                 f"Mejor media 100: {best_media:.1f}")
                        break
                else:
                    print(f"Episodio {episode}: recompensa {episode_reward:.1f}")
                    if fotogramas is not None:
                        import imageio
                        modelo = os.path.splitext(os.path.basename(self.model_file))[0]
                        nombre = modelo if modelo == self.perfil else f"{self.perfil}_{modelo}"
                        os.makedirs(os.path.join("runs", "videos"), exist_ok=True)
                        ruta = os.path.join("runs", "videos", f"{nombre}_partida{episode + 1}_{episode_reward:.0f}pts.mp4")
                        # Con frame_skip 4 hay 15 imagenes por segundo de juego real
                        # Se amplia 3 veces (160x210 -> 480x630) para que se vea bien en pantalla
                        grandes = [f.repeat(3, axis=0).repeat(3, axis=1) for f in fotogramas]
                        imageio.mimsave(ruta, grandes, fps=60 // self.frame_skip,
                                        macro_block_size=1)
                        print(f"   Vídeo guardado: {ruta}")
                    if partidas is not None and episode + 1 >= partidas:
                        break

        except KeyboardInterrupt:
            if is_training:
                print()
                self.log(f"Pausa en la partida {episode}: guardando estado…")
                self.guardar_estado(policy_dqn, target_dqn, estado_actual(episode))
                self.save_graph(rewards_per_episode, epsilon_history)
                self.log("Guardado. Para seguir: python agent_cnn.py <perfil> --train --continuar")
            else:
                print("\nPrueba terminada.")
        finally:
            env.close()

    def optimize(self, memory, policy_dqn, target_dqn):
        states, actions, rewards, new_states, terminations = memory.sample(self.mini_batch_size)

        with torch.no_grad():
            if self.double_dqn:
                mejores = policy_dqn(self.preparar(new_states)).argmax(dim=1)
                q_siguiente = target_dqn(self.preparar(new_states)).gather(1, mejores.unsqueeze(1)).squeeze(1)
            else:
                q_siguiente = target_dqn(self.preparar(new_states)).max(dim=1)[0]
            target_q = rewards + (1 - terminations) * self.discount_factor_g * q_siguiente

        current_q = policy_dqn(self.preparar(states)).gather(1, actions.unsqueeze(1)).squeeze(1)

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip:
            torch.nn.utils.clip_grad_norm_(policy_dqn.parameters(), self.grad_clip)
        self.optimizer.step()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrenar o probar un agente DQN (píxeles con CNN, o RAM)")
    parser.add_argument("perfil", help="Perfil del YAML, por ejemplo igual_cnn_s1")
    parser.add_argument("--train", action="store_true",
                        help="Entrenar. Sin esta opción, se prueba el modelo guardado")
    parser.add_argument("--continuar", action="store_true",
                        help="Seguir el entrenamiento donde se dejó")
    parser.add_argument("--modelo", help="Probar otro .pt en lugar del mejor modelo")
    parser.add_argument("--video", action="store_true",
                        help="En vez de abrir la ventana, guardar cada partida como .mp4 en runs/")
    parser.add_argument("--partidas", type=int,
                        help="Cuántas partidas jugar al probar (por defecto, sin fin)")
    args = parser.parse_args()

    agent = AgentCNN(args.perfil)
    if args.train:
        agent.run(is_training=True, render=False, continuar=args.continuar)
    else:
        if args.modelo:
            agent.model_file = args.modelo
        agent.run(is_training=False,
                  render="video" if args.video else True,
                  partidas=args.partidas if args.partidas else (3 if args.video else None))
