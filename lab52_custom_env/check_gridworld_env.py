from stable_baselines3.common.env_checker import check_env
from gridworld_env import GridWorldEnv


env = GridWorldEnv()

print("Mulai validasi GridWorldEnv...")
check_env(env, warn=True)
print("GridWorldEnv valid dan siap digunakan untuk training.")