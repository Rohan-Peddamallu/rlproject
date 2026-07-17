"""Roll out the trained policy and plot trajectories colored by outcome."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
import gymnasium as gym

import goal_reach_env  # registers the env

N_EPISODES = 24
model = PPO.load("ppo_goal_reach_obstacle")
env = gym.make("gymnasium_env/GoalReachObstacle-v0")
raw = env.unwrapped

fig, ax = plt.subplots(figsize=(6, 6))
ax.set_xlim(0, raw.size)
ax.set_ylim(0, raw.size)
ax.set_aspect("equal")
ax.add_patch(plt.Circle(raw.obstacle_pos, raw.obstacle_radius, color="red", alpha=0.35))

counts = {"goal": 0, "collision": 0, "timeout": 0}
for i in range(N_EPISODES):
    obs, info = env.reset(seed=5000 + i)
    path = [raw._agent_pos.copy()]
    start = raw._agent_pos.copy()
    goal = raw._goal_pos.copy()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        path.append(raw._agent_pos.copy())
        done = terminated or truncated
    path = np.array(path)
    if info.get("reached_goal"):
        color, key = "green", "goal"
    elif info.get("collided"):
        color, key = "red", "collision"
    else:
        color, key = "orange", "timeout"
    counts[key] += 1
    ax.plot(path[:, 0], path[:, 1], color=color, alpha=0.6, linewidth=1.2)
    ax.plot(*start, "o", color=color, markersize=4)
    ax.plot(*goal, "*", color=color, markersize=12)

env.close()
ax.set_title(
    f"Trained policy — {N_EPISODES} rollouts\n"
    f"goal {counts['goal']}  collision {counts['collision']}  timeout {counts['timeout']}  "
    f"(o=start, *=goal, red disk=obstacle)"
)
fig.tight_layout()
fig.savefig("rollouts.png", dpi=120)
print("counts:", counts)
print("saved rollouts.png")
