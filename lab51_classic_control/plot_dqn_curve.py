from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


CURRENT_DIR = Path(__file__).resolve().parent
LOG_DIR = CURRENT_DIR / "outputs" / "logs"
PLOT_DIR = CURRENT_DIR / "outputs" / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "dqn_cartpole.monitor.csv"


def smooth_curve(values, window=10):
    if len(values) < window:
        return values

    return np.convolve(values, np.ones(window) / window, mode="valid")


def main():
    if not LOG_FILE.exists():
        print(f"File log tidak ditemukan: {LOG_FILE}")
        return

    data = pd.read_csv(LOG_FILE, skiprows=1)

    rewards = data["r"].values
    episode_lengths = data["l"].values
    timesteps = np.cumsum(episode_lengths)

    rewards_smooth = smooth_curve(rewards, window=10)
    timesteps_smooth = timesteps[:len(rewards_smooth)]

    plt.figure(figsize=(10, 5))
    plt.plot(timesteps, rewards, alpha=0.35, label="Reward asli")
    plt.plot(timesteps_smooth, rewards_smooth, linewidth=2, label="Reward smoothed")

    plt.title("Learning Curve DQN pada CartPole-v1")
    plt.xlabel("Timesteps")
    plt.ylabel("Episode Reward")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    save_path = PLOT_DIR / "dqn_learning_curve.png"
    plt.savefig(save_path, dpi=150)
    plt.show()

    print(f"Grafik berhasil disimpan di: {save_path}")


if __name__ == "__main__":
    main()