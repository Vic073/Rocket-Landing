import sys
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

for name in sys.argv[1:]:
    model = PPO.load(name)
    env = gym.make("LunarLander-v3")
    env.reset(seed=123)
    rewards, lengths = evaluate_policy(
        model, env, n_eval_episodes=100, deterministic=True,
        return_episode_rewards=True,
    )
    rewards, lengths = np.array(rewards), np.array(lengths)
    print(f"{name}: score {rewards.mean():.1f} +/- {rewards.std():.1f}, "
          f"mean len {lengths.mean():.0f}, "
          f"hit 1000-frame limit {(lengths >= 1000).sum()}/100")
    env.close()