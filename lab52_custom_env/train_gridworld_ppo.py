from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy

from gridworld_env import GridWorldEnv


CURRENT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = CURRENT_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
LOG_DIR = OUTPUT_DIR / "logs"
PLOT_DIR = OUTPUT_DIR / "plots"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

TOTAL_TIMESTEPS = 100_000
EVAL_EPISODES = 10

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def smooth_curve(values, window=10):
    if len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode="valid")


def plot_learning_curve(log_file):
    data = pd.read_csv(log_file, skiprows=1)

    rewards = data["r"].values
    episode_lengths = data["l"].values
    timesteps = np.cumsum(episode_lengths)

    rewards_smooth = smooth_curve(rewards, window=10)
    timesteps_smooth = timesteps[:len(rewards_smooth)]

    plt.figure(figsize=(10, 5))
    plt.plot(timesteps, rewards, alpha=0.35, label="Reward asli")
    plt.plot(timesteps_smooth, rewards_smooth, linewidth=2, label="Reward smoothed")

    plt.title("Learning Curve PPO pada Custom GridWorld")
    plt.xlabel("Timesteps")
    plt.ylabel("Episode Reward")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    save_path = PLOT_DIR / "ppo_gridworld_learning_curve.png"
    plt.savefig(save_path, dpi=150)
    plt.show()

    print(f"Grafik learning curve disimpan di: {save_path}")


def main():
    print("=" * 60)
    print("LAB 5.2 - Training PPO pada Custom GridWorld")
    print("=" * 60)
    print(f"Device digunakan: {DEVICE}")

    env = GridWorldEnv()
    env = Monitor(env, filename=str(LOG_DIR / "ppo_gridworld"))

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=1,
        device=DEVICE,
        seed=42,
    )

    print("\nMulai training PPO di GridWorld...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS)

    model_path = MODEL_DIR / "ppo_gridworld"
    model.save(str(model_path))

    print(f"\nModel PPO GridWorld disimpan di: {model_path}.zip")

    print("\nEvaluasi model selama 10 episode...")
    mean_reward, std_reward = evaluate_policy(
        model,
        env,
        n_eval_episodes=EVAL_EPISODES,
        deterministic=True,
    )

    print("=" * 60)
    print("HASIL EVALUASI PPO GRIDWORLD")
    print("=" * 60)
    print(f"Mean reward: {mean_reward:.2f}")
    print(f"Std reward : {std_reward:.2f}")

    env.close()

    log_file = LOG_DIR / "ppo_gridworld.monitor.csv"
    if log_file.exists():
        plot_learning_curve(log_file)
    else:
        print("File log tidak ditemukan, grafik belum dibuat.")


if __name__ == "__main__":
    main()