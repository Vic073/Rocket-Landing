import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from reward_wrappers import TimePenaltyWrapper

env = Monitor(gym.make("LunarLander-v3"))      # Monitor sees the ORIGINAL reward
env = TimePenaltyWrapper(env, penalty=0.05)    # PPO learns from the SHAPED reward

model = PPO("MlpPolicy", env, verbose=1, seed=0)
model.learn(total_timesteps=1_000_000)
model.save("ppo_time_penalty")

env.close()