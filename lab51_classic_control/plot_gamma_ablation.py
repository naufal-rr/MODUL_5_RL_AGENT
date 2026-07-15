from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


CURRENT_DIR = Path(__file__).resolve().parent
LOG_DIR = CURRENT_DIR / "outputs" / "logs"
PLOT_DIR = CURRENT_DIR / "outputs" / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)

PPO_GAMMA_099_LOG = LOG_DIR / "ppo_cartpole.monitor.csv"
PPO_GAMMA_09_LOG = LOG_DIR / "ppo_gamma09_cartpole.monitor.csv"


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
    gamma099_timesteps, gamma099_rewards = read_monitor(PPO_GAMMA_099_LOG)
    gamma09_timesteps, gamma09_rewards = read_monitor(PPO_GAMMA_09_LOG)

    gamma099_smooth = smooth_curve(gamma099_rewards, window=10)
    gamma09_smooth = smooth_curve(gamma09_rewards, window=10)

    gamma099_timesteps_smooth = gamma099_timesteps[:len(gamma099_smooth)]
    gamma09_timesteps_smooth = gamma09_timesteps[:len(gamma09_smooth)]

    plt.figure(figsize=(10, 5))

    plt.plot(
        gamma099_timesteps_smooth,
        gamma099_smooth,
        label="PPO Gamma 0.99",
        linewidth=2
    )

    plt.plot(
        gamma09_timesteps_smooth,
        gamma09_smooth,
        label="PPO Gamma 0.90",
        linewidth=2
    )

    plt.title("Gamma Ablation PPO pada CartPole-v1")
    plt.xlabel("Timesteps")
    plt.ylabel("Episode Reward (Smoothed)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    save_path = PLOT_DIR / "gamma_ablation_ppo.png"
    plt.savefig(save_path, dpi=150)
    plt.show()

    print(f"Grafik gamma ablation berhasil disimpan di: {save_path}")


if __name__ == "__main__":
    main()