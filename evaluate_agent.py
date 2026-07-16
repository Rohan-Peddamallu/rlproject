"""
evaluate_agent.py

Runs the trained PPO model headless for many episodes and plots evidence
that the policy actually works: reward per evaluation episode, the
success/collision/timeout breakdown, a rolling success rate, and a handful
of sample trajectories showing the agent steering around the obstacle to
the goal.

Usage:
    python evaluate_agent.py [--episodes 100] [--model ppo_goal_reach_obstacle]
"""

import argparse

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

import goal_reach_env  # noqa: F401  (registers "gymnasium_env/GoalReachObstacle-v0")

# Reference palette (see dataviz skill).
BLUE = "#2a78d6"
STATUS = {
    "goal": ("#0ca30c", "Reached goal"),
    "collision": ("#d03b3b", "Collided"),
    "timeout": ("#fab219", "Timed out"),
}
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"


def style_axis(ax, title, x_grid=False, y_grid=True):
    ax.set_title(title, fontsize=11, color=INK_PRIMARY, loc="left", pad=8)
    if y_grid:
        ax.grid(axis="y", color=GRIDLINE, linewidth=1, zorder=0)
    if x_grid:
        ax.grid(axis="x", color=GRIDLINE, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=INK_MUTED, labelsize=9, length=0)
    ax.set_facecolor(SURFACE)


def run_episodes(model, env, n_episodes, n_trajectories):
    rewards, outcomes = [], []
    trajectories = []

    for ep in range(n_episodes):
        obs, info = env.reset()
        path = [env.unwrapped._agent_pos.copy()]
        terminated = truncated = False
        total_reward = 0.0
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            path.append(env.unwrapped._agent_pos.copy())

        outcome = "goal" if info.get("reached_goal") else ("collision" if info.get("collided") else "timeout")
        rewards.append(total_reward)
        outcomes.append(outcome)
        if len(trajectories) < n_trajectories:
            trajectories.append(
                {
                    "path": np.array(path),
                    "goal": env.unwrapped._goal_pos.copy(),
                    "outcome": outcome,
                }
            )

    return rewards, outcomes, trajectories


def plot_report(rewards, outcomes, trajectories, env, out_path):
    n = len(rewards)
    colors = [STATUS[o][0] for o in outcomes]
    success_rate = np.mean([o == "goal" for o in outcomes]) * 100

    fig = plt.figure(figsize=(15, 10))
    fig.patch.set_facecolor(SURFACE)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.1, 0.9, 1], hspace=0.55, wspace=0.35)

    # A: reward per evaluation episode, colored by outcome
    ax_reward = fig.add_subplot(gs[0, 0:2])
    ax_reward.scatter(range(n), rewards, c=colors, s=22, zorder=3)
    mean_reward = float(np.mean(rewards))
    ax_reward.axhline(mean_reward, color=INK_SECONDARY, linewidth=1, linestyle="--", zorder=2)
    ax_reward.text(
        n * 1.01, mean_reward, f"mean {mean_reward:.1f}", fontsize=9, color=INK_SECONDARY, va="center"
    )
    style_axis(ax_reward, f"Reward per evaluation episode (n={n})")
    ax_reward.set_xlabel("episode", fontsize=9, color=INK_SECONDARY)
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", color=c, label=label)
        for c, label in STATUS.values()
    ]
    ax_reward.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")

    # B: outcome breakdown
    ax_outcome = fig.add_subplot(gs[0, 2:4])
    counts = pd.Series(outcomes).value_counts()
    order = ["goal", "collision", "timeout"]
    values = [counts.get(k, 0) for k in order]
    bar_colors = [STATUS[k][0] for k in order]
    labels = [STATUS[k][1] for k in order]
    bars = ax_outcome.bar(labels, values, color=bar_colors, width=0.6, zorder=3)
    for bar, v in zip(bars, values):
        pct = 100 * v / n
        ax_outcome.text(
            bar.get_x() + bar.get_width() / 2, v, f"{v} ({pct:.0f}%)",
            ha="center", va="bottom", fontsize=9, color=INK_PRIMARY,
        )
    style_axis(ax_outcome, "Outcome breakdown")

    # C: rolling success rate across evaluation episodes
    ax_success = fig.add_subplot(gs[1, :])
    window = max(5, n // 10)
    rolling = pd.Series([o == "goal" for o in outcomes]).rolling(window, min_periods=1).mean() * 100
    ax_success.plot(range(n), rolling, color=BLUE, linewidth=1.8)
    ax_success.set_ylim(-5, 105)
    ax_success.axhline(success_rate, color=INK_SECONDARY, linewidth=1, linestyle="--", zorder=2)
    style_axis(ax_success, f"Rolling success rate (window={window}) — overall {success_rate:.0f}%")
    ax_success.set_xlabel("episode", fontsize=9, color=INK_SECONDARY)
    ax_success.set_ylabel("% reached goal", fontsize=9, color=INK_SECONDARY)

    # D: sample trajectories
    n_traj = min(len(trajectories), 4)
    for i, traj in enumerate(trajectories[:n_traj]):
        ax = fig.add_subplot(gs[2, i])
        ax.set_xlim(0, env.unwrapped.size)
        ax.set_ylim(0, env.unwrapped.size)
        ax.set_aspect("equal")
        obstacle = plt.Circle(
            env.unwrapped.obstacle_pos, env.unwrapped.obstacle_radius, color="#d03b3b", alpha=0.15, zorder=1
        )
        goal_zone = plt.Circle(traj["goal"], env.unwrapped.goal_radius, color="#0ca30c", alpha=0.2, zorder=1)
        ax.add_patch(obstacle)
        ax.add_patch(goal_zone)
        path = traj["path"]
        color = STATUS[traj["outcome"]][0]
        ax.plot(path[:, 0], path[:, 1], color=color, linewidth=1.6, zorder=3)
        ax.plot(*path[0], marker="o", markersize=5, color=INK_SECONDARY, zorder=4)  # start
        ax.plot(*path[-1], marker="s", markersize=5, color=color, zorder=4)  # end
        ax.set_title(STATUS[traj["outcome"]][1], fontsize=8, color=INK_PRIMARY, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(GRIDLINE)
        ax.set_facecolor(SURFACE)
    for j in range(n_traj, 4):
        fig.add_subplot(gs[2, j]).axis("off")

    fig.suptitle("PPO agent evaluation — is the policy working?", fontsize=13, color=INK_PRIMARY, x=0.01, ha="left")
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    print(f"Saved {out_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ppo_goal_reach_obstacle")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--trajectories", type=int, default=4, help="Number of sample paths to draw (max 4, one per grid column).")
    parser.add_argument("--out", default="evaluation_report.png")
    args = parser.parse_args()

    model = PPO.load(args.model)
    env = gym.make("gymnasium_env/GoalReachObstacle-v0")

    rewards, outcomes, trajectories = run_episodes(model, env, args.episodes, min(args.trajectories, 4))
    env.close()

    print(f"Episodes: {len(rewards)}")
    print(f"Mean reward: {np.mean(rewards):.2f}")
    print(f"Success rate: {100 * np.mean([o == 'goal' for o in outcomes]):.1f}%")
    print(f"Collision rate: {100 * np.mean([o == 'collision' for o in outcomes]):.1f}%")
    print(f"Timeout rate: {100 * np.mean([o == 'timeout' for o in outcomes]):.1f}%")

    plot_report(rewards, outcomes, trajectories, env, args.out)


if __name__ == "__main__":
    main()
