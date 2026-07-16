"""
watch_agent.py

Loads the trained PPO model and runs it live with rendering so you can
watch the agent navigate to the goal while avoiding the obstacle.
"""

import time

import gymnasium as gym
import numpy as np
from PIL import Image
from stable_baselines3 import PPO

import goal_reach_env  # noqa: F401  (registers "gymnasium_env/GoalReachObstacle-v0")

MODEL_PATH = "ppo_goal_reach_obstacle"
N_EPISODES = 20
STEP_PAUSE = 0.03  # seconds, slows down rendering so it's watchable

SAVE_SCREENSHOT = "watch_agent_screenshot.png"  # set to None to skip
SAVE_GIF = "watch_agent.gif"  # set to None to skip
GIF_EPISODES = 20  # how many (leading) episodes to include in the gif


def _capture_frame(env):
    """Grab the current matplotlib canvas as a PIL image, if rendering is active."""
    fig = env.unwrapped._fig
    if fig is None:
        return None
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    # .copy(): buffer_rgba() is a view into Agg's internal buffer, which gets
    # overwritten on the next draw() — without copying, every "frame" would
    # alias the same memory and collapse to one frame when saved as a gif.
    buf = np.array(fig.canvas.buffer_rgba(), dtype=np.uint8)
    scale = round((buf.size / 4 / (w * h)) ** 0.5)  # handles retina/HiDPI 2x buffers
    buf = buf.reshape(h * scale, w * scale, 4)
    return Image.fromarray(buf, mode="RGBA").convert("RGB")


def main():
    model = PPO.load(MODEL_PATH)
    env = gym.make("gymnasium_env/GoalReachObstacle-v0", render_mode="human")

    gif_frames = []
    last_frame = None

    for ep in range(1, N_EPISODES + 1):
        obs, info = env.reset()
        terminated = truncated = False
        total_reward = 0.0
        while not (terminated or truncated):
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            time.sleep(STEP_PAUSE)

            frame = _capture_frame(env)
            if frame is not None:
                last_frame = frame
                if ep <= GIF_EPISODES:
                    gif_frames.append(frame)

        outcome = "REACHED GOAL" if info.get("reached_goal") else (
            "COLLIDED" if info.get("collided") else "TIMED OUT"
        )
        print(f"Episode {ep}: {outcome}, total_reward={total_reward:.2f}")

    env.close()

    if SAVE_SCREENSHOT and last_frame is not None:
        last_frame.save(SAVE_SCREENSHOT)
        print(f"Saved screenshot to {SAVE_SCREENSHOT}")

    if SAVE_GIF and gif_frames:
        gif_frames[0].save(
            SAVE_GIF,
            save_all=True,
            append_images=gif_frames[1:],
            duration=int(STEP_PAUSE * 1000),
            loop=0,
        )
        print(f"Saved gif to {SAVE_GIF} ({len(gif_frames)} frames)")


if __name__ == "__main__":
    main()
