import gymnasium as gym
import ale_py

gym.register_envs(ale_py)

env = gym.make("ALE/MsPacman-v5", obs_type="ram", render_mode="human")

print(env.observation_space)
print(env.action_space)
print(env.unwrapped.get_action_meanings())

state, info = env.reset(seed=42)
total = 0.0

while True:
    action = env.action_space.sample()
    state, reward, terminated, truncated, info = env.step(action)
    total += reward
    if terminated or truncated:
        break

print("Puntos:", total, "| Vidas al final:", info["lives"])
env.close()