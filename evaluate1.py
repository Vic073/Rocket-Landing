import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

model = PPO.load("ppo_fixed_seed2")
env = gym.make("LunarLander-v3")
env.reset(seed=123)   # fixes the starting conditions

mean, std = evaluate_policy(model, env, n_eval_episodes=100, deterministic=True)
print(f"mean reward over 100 episodes: {mean:.1f} +/- {std:.1f}")