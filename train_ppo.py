import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

import goal_reach_env  


def make_env(render_mode=None):
    env = gym.make("gymnasium_env/GoalReachObstacle-v0", render_mode=render_mode)
    return Monitor(env)


def main():
    env = make_env()

    check_env(env.unwrapped)
    print("Environment passed Stable-Baselines3's checker.")

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=lambda progress_remaining: progress_remaining * 3e-4,
        seed=42,
        verbose=1,
        tensorboard_log="./ppo_goal_reach_tensorboard/",
    )

    TOTAL_TIMESTEPS = 1_000_000
    model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=True)

    model.save("ppo_goal_reach_obstacle")
    print("Saved trained model to ppo_goal_reach_obstacle.zip")

    eval_env = gym.make("gymnasium_env/GoalReachObstacle-v0", render_mode="human")
    obs, info = eval_env.reset()
    for _ in range(200):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = eval_env.step(action)
        if terminated or truncated:
            print(f"Episode ended: reached_goal={info.get('reached_goal')}, collided={info.get('collided')}")
            obs, info = eval_env.reset()
    eval_env.close()


if __name__ == "__main__":
    main()
