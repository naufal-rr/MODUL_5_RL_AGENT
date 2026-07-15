from pathlib import Path

import gymnasium as gym
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy


CURRENT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = CURRENT_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
LOG_DIR = OUTPUT_DIR / "logs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

ENV_ID = "CartPole-v1"
TOTAL_TIMESTEPS = 50_000
EVAL_EPISODES = 10

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    print("=" * 60)
    print("LAB 5.1 - Training PPO Gamma 0.9 pada CartPole-v1")
    print("=" * 60)
    print(f"Device digunakan: {DEVICE}")

    env = gym.make(ENV_ID)
    env = Monitor(env, filename=str(LOG_DIR / "ppo_gamma09_cartpole"))

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        n_epochs=10,
        gamma=0.9,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=1,
        device=DEVICE,
        seed=42,
    )

    print("\nMulai training PPO dengan gamma 0.9...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS)

    model_path = MODEL_DIR / "ppo_gamma09_cartpole"
    model.save(str(model_path))

    print(f"\nModel PPO gamma 0.9 berhasil disimpan di: {model_path}.zip")

    print("\nEvaluasi model selama 10 episode...")
    mean_reward, std_reward = evaluate_policy(
        model,
        env,
        n_eval_episodes=EVAL_EPISODES,
        deterministic=True,
    )

    print("=" * 60)
    print("HASIL EVALUASI PPO GAMMA 0.9")
    print("=" * 60)
    print(f"Mean reward: {mean_reward:.2f}")
    print(f"Std reward : {std_reward:.2f}")

    env.close()


if __name__ == "__main__":
    main()