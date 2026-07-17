"""Live visualization: watch the trained policy drive to the goal in real time.

Run:  venv/bin/python viz_live.py
A matplotlib window opens and keeps playing fresh episodes. Close it to stop.
"""
import gymnasium as gym
from stable_baselines3 import PPO

import goal_reach_env  # registers the env

model = PPO.load("ppo_goal_reach_obstacle")
env = gym.make("gymnasium_env/GoalReachObstacle-v0", render_mode="human")

episode = 0
obs, info = env.reset(seed=5000)
try:
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            outcome = (
                "GOAL" if info.get("reached_goal")
                else "COLLISION" if info.get("collided")
                else "timeout"
            )
            print(f"episode {episode:3d}: {outcome}")
            episode += 1
            obs, info = env.reset(seed=5000 + episode)
except KeyboardInterrupt:
    pass
finally:
    env.close()
