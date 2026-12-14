import sys
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from reward_wrappers import ImprovementWrapper

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0

env = Monitor(gym.make("LunarLander-v3"))
env = ImprovementWrapper(env, weight=10.0, fee=0.05)

model = PPO("MlpPolicy", env, verbose=1, seed=seed)
model.learn(total_timesteps=1_000_000)
model.save(f"ppo_fixed_seed{seed}")
env.close()
