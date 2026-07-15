import gymnasium as gym

env = gym.make("CartPole-v1")

obs, info = env.reset()

print("Environment berhasil dibuat.")
print("Observation awal:", obs)
print("Action space:", env.action_space)
print("Observation space:", env.observation_space)

for step in range(10):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    print(f"Step {step + 1}: action={action}, reward={reward}")

    if terminated or truncated:
        obs, info = env.reset()

env.close()

print("Tes CartPole selesai.")