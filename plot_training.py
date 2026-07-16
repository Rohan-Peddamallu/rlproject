"""
plot_training.py

Reads the SB3/TensorBoard event logs written during training and plots the
learning curves: episode reward, episode length, and the PPO diagnostics
that indicate whether training is actually converging (loss, entropy,
explained variance, approx KL).

Usage:
    python plot_training.py [--logdir ppo_goal_reach_tensorboard] [--run PPO_4]
"""

import argparse
import os

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# Reference palette (see dataviz skill): categorical slot 1 (blue) for a
# single-series line, chart chrome in muted ink/gridline tones.
BLUE = "#2a78d6"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

METRICS = [
    ("rollout/ep_rew_mean", "Episode reward (mean)"),
    ("rollout/ep_len_mean", "Episode length (mean)"),
    ("train/entropy_loss", "Entropy loss"),
    ("train/explained_variance", "Explained variance"),
    ("train/value_loss", "Value loss"),
    ("train/approx_kl", "Approx. KL divergence"),
]


def latest_run(logdir: str) -> str:
    runs = [d for d in os.listdir(logdir) if os.path.isdir(os.path.join(logdir, d))]
    if not runs:
        raise FileNotFoundError(f"No run directories found under {logdir}")
    return sorted(runs, key=lambda r: os.path.getmtime(os.path.join(logdir, r)))[-1]


def style_axis(ax, title):
    ax.set_title(title, fontsize=11, color=INK_PRIMARY, loc="left", pad=8)
    ax.grid(axis="y", color=GRIDLINE, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=INK_MUTED, labelsize=9, length=0)
    ax.set_xlabel("timesteps", fontsize=9, color=INK_SECONDARY)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logdir", default="ppo_goal_reach_tensorboard")
    parser.add_argument("--run", default=None, help="Run subdir, e.g. PPO_4. Defaults to the most recent run.")
    parser.add_argument("--out", default="training_progress.png")
    args = parser.parse_args()

    run = args.run or latest_run(args.logdir)
    run_path = os.path.join(args.logdir, run)
    print(f"Reading TensorBoard logs from {run_path}")

    ea = EventAccumulator(run_path)
    ea.Reload()
    available = set(ea.Tags()["scalars"])

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.patch.set_facecolor("#fcfcfb")
    axes = axes.flatten()

    for ax, (tag, label) in zip(axes, METRICS):
        if tag not in available:
            ax.axis("off")
            continue
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        ax.set_facecolor("#fcfcfb")
        ax.plot(steps, values, color=BLUE, linewidth=1.6, solid_capstyle="round")
        style_axis(ax, label)

    fig.suptitle(f"PPO training progress — {run}", fontsize=13, color=INK_PRIMARY, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(args.out, dpi=150, facecolor=fig.get_facecolor())
    print(f"Saved {args.out}")
    plt.show()


if __name__ == "__main__":
    main()
