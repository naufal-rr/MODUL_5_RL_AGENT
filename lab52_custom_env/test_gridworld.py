from gridworld_env import GridWorldEnv


env = GridWorldEnv()

obs, info = env.reset()

print("GridWorld berhasil dibuat.")
print("Observation awal:", obs)
print("Action space:", env.action_space)
print("Observation space:", env.observation_space)
print("\nPosisi awal:")
env.render()

for step in range(10):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    print(f"Step {step + 1}")
    print("Action:", action)
    print("Observation:", obs)
    print("Reward:", reward)
    print("Terminated:", terminated)
    print("Truncated:", truncated)
    env.render()

    if terminated or truncated:
        break

env.close()
print("Tes GridWorld selesai.")