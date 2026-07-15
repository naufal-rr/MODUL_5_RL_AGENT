from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


CURRENT_DIR = Path(__file__).resolve().parent
LOG_DIR = CURRENT_DIR / "outputs" / "logs"
PLOT_DIR = CURRENT_DIR / "outputs" / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)

SPARSE_LOG = LOG_DIR / "ppo_gridworld_sparse.monitor.csv"
SHAPED_LOG = LOG_DIR / "ppo_gridworld.monitor.csv"


def smooth_curve(values, window=10):
    if len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode="valid")


def read_monitor(file_path):
    if not file_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {file_path}")

    data = pd.read_csv(file_path, skiprows=1)

    rewards = data["r"].values
    episode_lengths = data["l"].values
    timesteps = np.cumsum(episode_lengths)

    return timesteps, rewards


def main():
    sparse_timesteps, sparse_rewards = read_monitor(SPARSE_LOG)
    shaped_timesteps, shaped_rewards = read_monitor(SHAPED_LOG)

    sparse_smooth = smooth_curve(sparse_rewards, window=10)
    shaped_smooth = smooth_curve(shaped_rewards, window=10)

    sparse_timesteps_smooth = sparse_timesteps[:len(sparse_smooth)]
    shaped_timesteps_smooth = shaped_timesteps[:len(shaped_smooth)]

    plt.figure(figsize=(10, 5))

    plt.plot(
        sparse_timesteps_smooth,
        sparse_smooth,
        label="Sparse Reward",
        linewidth=2
    )

    plt.plot(
        shaped_timesteps_smooth,
        shaped_smooth,
        label="Shaped Reward",
        linewidth=2
    )

    plt.title("Perbandingan Sparse Reward vs Shaped Reward pada GridWorld")
    plt.xlabel("Timesteps")
    plt.ylabel("Episode Reward (Smoothed)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    save_path = PLOT_DIR / "sparse_vs_shaped_gridworld.png"
    plt.savefig(save_path, dpi=150)
    plt.show()

    print(f"Grafik perbandingan disimpan di: {save_path}")


if __name__ == "__main__":
    main()