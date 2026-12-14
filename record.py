import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

model = PPO.load("ppo_baseline") #edit model name

env = gym.make("LunarLander-v3", render_mode="rgb_array")
env = RecordVideo(
    env,
    video_folder="videos",
    name_prefix="train_fixed_seed2",
    episode_trigger=lambda ep: True,   # record every episode
)

for ep in range(5):
    obs, info = env.reset()
    done, total = False, 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        done = terminated or truncated
    print(f"episode {ep}: {total:.1f}")

env.close()