import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

import goal_reach_env  


def make_env(render_mode=None):
    env = gym.make("gymnasium_env/GoalReachObstacle-v0", render_mode=render_mode)
    return Monitor(env)


def evaluate_success_rate(model, n_episodes=200, seed=10_000):
    """Roll out the deterministic policy and report goal/collision/timeout rates."""
    eval_env = gym.make("gymnasium_env/GoalReachObstacle-v0")
    reached, collided, timeout = 0, 0, 0
    for i in range(n_episodes):
        obs, info = eval_env.reset(seed=seed + i)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated
        if info.get("reached_goal"):
            reached += 1
        elif info.get("collided"):
            collided += 1
        else:
            timeout += 1
    eval_env.close()
    n = float(n_episodes)
    print(
        f"Eval over {n_episodes} episodes: "
        f"success={reached / n:.1%}  collision={collided / n:.1%}  timeout={timeout / n:.1%}"
    )
    return reached / n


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

    evaluate_success_rate(model)



if __name__ == "__main__":
    main()
