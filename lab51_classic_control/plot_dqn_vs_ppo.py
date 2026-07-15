from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


CURRENT_DIR = Path(__file__).resolve().parent
LOG_DIR = CURRENT_DIR / "outputs" / "logs"
PLOT_DIR = CURRENT_DIR / "outputs" / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)

DQN_LOG = LOG_DIR / "dqn_cartpole.monitor.csv"
PPO_LOG = LOG_DIR / "ppo_cartpole.monitor.csv"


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
    dqn_timesteps, dqn_rewards = read_monitor(DQN_LOG)
    ppo_timesteps, ppo_rewards = read_monitor(PPO_LOG)

    dqn_smooth = smooth_curve(dqn_rewards, window=10)
    ppo_smooth = smooth_curve(ppo_rewards, window=10)

    dqn_timesteps_smooth = dqn_timesteps[:len(dqn_smooth)]
    ppo_timesteps_smooth = ppo_timesteps[:len(ppo_smooth)]

    plt.figure(figsize=(10, 5))

    plt.plot(
        dqn_timesteps_smooth,
        dqn_smooth,
        label="DQN",
        linewidth=2
    )

    plt.plot(
        ppo_timesteps_smooth,
        ppo_smooth,
        label="PPO",
        linewidth=2
    )

    plt.title("Perbandingan Learning Curve DQN vs PPO pada CartPole-v1")
    plt.xlabel("Timesteps")
    plt.ylabel("Episode Reward (Smoothed)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    save_path = PLOT_DIR / "learning_curve_dqn_vs_ppo.png"
    plt.savefig(save_path, dpi=150)
    plt.show()

    print(f"Grafik perbandingan berhasil disimpan di: {save_path}")


if __name__ == "__main__":
    main()