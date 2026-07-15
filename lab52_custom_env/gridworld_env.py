import gymnasium as gym
from gymnasium import spaces
import numpy as np


class GridWorldEnv(gym.Env):
    """
    Custom GridWorld 5x5 sederhana.

    Tujuan:
    Agent bergerak dari start menuju goal.
    Agent mendapat reward positif jika sampai goal,
    reward negatif kecil untuk setiap langkah,
    dan penalti jika menabrak obstacle.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, size=5, max_steps=50):
        super().__init__()

        self.size = size
        self.max_steps = max_steps

        # Aksi: 0 atas, 1 bawah, 2 kiri, 3 kanan
        self.action_space = spaces.Discrete(4)

        # Observasi: posisi agent dalam bentuk [row, col]
        self.observation_space = spaces.Box(
            low=0,
            high=size - 1,
            shape=(2,),
            dtype=np.int32
        )

        self.start_pos = np.array([0, 0], dtype=np.int32)
        self.goal_pos = np.array([size - 1, size - 1], dtype=np.int32)

        self.obstacles = {
            (1, 1),
            (1, 3),
            (2, 3),
            (3, 0),
            (4, 2),
        }

        self.agent_pos = None
        self.steps = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.agent_pos = self.start_pos.copy()
        self.steps = 0

        observation = self.agent_pos.copy()
        info = {}

        return observation, info

    def step(self, action):
        self.steps += 1

        old_pos = self.agent_pos.copy()
        new_pos = self.agent_pos.copy()

        if action == 0:      # atas
            new_pos[0] -= 1
        elif action == 1:    # bawah
            new_pos[0] += 1
        elif action == 2:    # kiri
            new_pos[1] -= 1
        elif action == 3:    # kanan
            new_pos[1] += 1

        # Cek keluar batas grid
        out_of_bounds = (
            new_pos[0] < 0 or new_pos[0] >= self.size or
            new_pos[1] < 0 or new_pos[1] >= self.size
        )

        # Cek obstacle
        hit_obstacle = tuple(new_pos) in self.obstacles

        if out_of_bounds or hit_obstacle:
            self.agent_pos = old_pos
            reward = -1.0
        else:
            self.agent_pos = new_pos
            reward = -0.1

        reached_goal = np.array_equal(self.agent_pos, self.goal_pos)

        if reached_goal:
            reward = 10.0

        terminated = reached_goal
        truncated = self.steps >= self.max_steps

        observation = self.agent_pos.copy()

        info = {
            "position": self.agent_pos.copy(),
            "steps": self.steps,
            "reached_goal": reached_goal
        }

        return observation, reward, terminated, truncated, info

    def render(self):
        grid = [["." for _ in range(self.size)] for _ in range(self.size)]

        for r, c in self.obstacles:
            grid[r][c] = "X"

        sr, sc = self.start_pos
        gr, gc = self.goal_pos
        ar, ac = self.agent_pos

        grid[sr][sc] = "S"
        grid[gr][gc] = "G"
        grid[ar][ac] = "A"

        print("\n".join(" ".join(row) for row in grid))
        print()