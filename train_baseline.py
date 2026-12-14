import sys
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

seed = int(sys.argv[1])

env = Monitor(gym.make("LunarLander-v3"))

model = PPO("MlpPolicy", env, verbose=1, seed=seed)
model.learn(total_timesteps=1_000_000)
model.save(f"ppo_baseline_seed{seed}")

env.close()