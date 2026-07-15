from pathlib import path


import gymnasium as gym
import torch

from stable_baselines3 import DQN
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
    print("LAB 5.1 - Training DQN pada CartPole-v1")
    print("=" * 60)
    print(f"Device digunakan: {DEVICE}")

    env = gym.make(ENV_ID)
    env = Monitor(env, filename=str(LOG_DIR / "dqn_cartpole"))

    model = DQN(
        policy="MlpPolicy",
        env=env,
        learning_rate=1e-3,
        buffer_size=50_000,
        learning_starts=1_000,
        batch_size=64,
        gamma=0.99,
        exploration_fraction=0.25,
        exploration_final_eps=0.05,
        target_update_interval=500,
        train_freq=4,
        gradient_steps=1,
        verbose=1,
        device=DEVICE,
        seed=42,
    )

    print("\nMulai training DQN...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS)

    model_path = MODEL_DIR / "dqn_cartpole"
    model.save(str(model_path))

    print(f"\nModel DQN berhasil disimpan di: {model_path}.zip")

    print("\nEvaluasi model selama 10 episode...")
    mean_reward, std_reward = evaluate_policy(
        model,
        env,
        n_eval_episodes=EVAL_EPISODES,
        deterministic=True,
    )

    print("=" * 60)
    print("HASIL EVALUASI DQN")
    print("=" * 60)
    print(f"Mean reward: {mean_reward:.2f}")
    print(f"Std reward : {std_reward:.2f}")

    env.close()


if __name__ == "__main__":
    main()