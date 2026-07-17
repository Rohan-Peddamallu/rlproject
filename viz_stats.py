"""Evaluate the trained policy and plot outcome stats (success/collision/timeout)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
import gymnasium as gym

import goal_reach_env  # registers the env

N_EPISODES = 200
model = PPO.load("ppo_goal_reach_obstacle")
env = gym.make("gymnasium_env/GoalReachObstacle-v0")

counts = {"Goal reached": 0, "Collision": 0, "Timeout": 0}
for i in range(N_EPISODES):
    obs, info = env.reset(seed=10_000 + i)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    if info.get("reached_goal"):
        counts["Goal reached"] += 1
    elif info.get("collided"):
        counts["Collision"] += 1
    else:
        counts["Timeout"] += 1
env.close()
print("counts:", counts)

# --- chart -----------------------------------------------------------------
# Status colors (reserved: good / critical / warning), never a categorical rainbow.
STATUS = {
    "Goal reached": "#2e7d32",  # good  (green)
    "Collision":    "#c62828",  # critical (red)
    "Timeout":      "#f9a825",  # warning (amber)
}
INK, MUTED, GRID = "#1a1a1a", "#666666", "#e6e6e6"

labels = list(counts.keys())
vals = [counts[k] for k in labels]
pct = [100 * v / N_EPISODES for v in vals]
y = np.arange(len(labels))[::-1]  # first label on top

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh(y, pct, height=0.6, color=[STATUS[k] for k in labels], zorder=3)

for yi, p, v in zip(y, pct, vals):
    ax.text(p + 1.5, yi, f"{p:.1f}%  ({v}/{N_EPISODES})",
            va="center", ha="left", color=INK, fontsize=11)

ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=11, color=INK)
ax.set_xlim(0, 100)
ax.set_xlabel("share of episodes", color=MUTED, fontsize=10)
ax.set_title(f"Trained PPO policy — outcomes over {N_EPISODES} episodes",
             fontsize=13, color=INK, pad=12, loc="left")
ax.xaxis.grid(True, color=GRID, zorder=0)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(length=0, colors=MUTED)
fig.tight_layout()
fig.savefig("outcome_stats.png", dpi=130)
print("saved outcome_stats.png")
