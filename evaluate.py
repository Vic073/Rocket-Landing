import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

for name in ["ppo_fixed_seed2"]:
    model = PPO.load(name)
    env = gym.make("LunarLander-v3")
    env.reset(seed=123)
    rewards, lengths = evaluate_policy(
        model, env, n_eval_episodes=100, deterministic=True,
        return_episode_rewards=True,
    )
    lengths = np.array(lengths)
    print(f"{name}: mean len {lengths.mean():.0f}, "
          f"hit 1000-frame limit: {(lengths >= 1000).sum()}/100")
    env.close()