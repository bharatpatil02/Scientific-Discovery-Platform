import gymnasium as gym
from gymnasium import spaces
import numpy as np

class MoleculeEnv(gym.Env):

    def __init__(self):

        super().__init__()

        self.action_space = spaces.Discrete(3)

        self.observation_space = spaces.Box(
            low=0,
            high=100,
            shape=(3,),
            dtype=np.float32
        )

        self.state = np.array(
            [50, 5, 5],
            dtype=np.float32
        )

    def reset(self, seed=None, options=None):

        self.state = np.array(
            [50, 5, 5],
            dtype=np.float32
        )

        return self.state, {}

    def step(self, action):

        if action == 0:
            self.state[0] += 1

        elif action == 1:
            self.state[1] += 1

        elif action == 2:
            self.state[2] += 1

        reward = (
            self.state[0] * 0.1
            + self.state[1]
            - self.state[2] * 0.5
        )

        terminated = False

        truncated = False

        return (
            self.state,
            reward,
            terminated,
            truncated,
            {}
        )
    
    