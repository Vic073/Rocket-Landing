import gymnasium as gym
import os
os.environ.setdefault("PROCESSOR_IDENTIFIER", "AMD64")

env = gym.make("LunarLander-v3", render_mode="human")
obs, info = env.reset(seed=0)

for step in range(500):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(step, obs.round(2), round(reward, 2))
    if terminated or truncated:
        print("episode ended, resetting\n")
        obs, info = env.reset()

env.close()