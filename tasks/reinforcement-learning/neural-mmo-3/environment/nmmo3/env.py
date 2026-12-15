"""The batched Neural MMO 3 environment, over the evaluator's own C library (build/libtask.so).

    from env import Vector

    players = Vector(count, seed)        # count players: count / PLAYERS fresh worlds of 64 players
    players.observations                 # [count, OBS] float32, each player's current observation
    players.step(actions)                # actions: [count, len(ACTION_SIZES)] int32, one per player
    players.rewards, players.terminals   # [count] float32, each player's reward and done flag
    players.scores                       # [count] float32, its world's score so far
    players.close()

count is a multiple of PLAYERS, at most 2048. Making a Vector makes and resets the worlds:
task_vector hashes seed into one world seed per world, and the worlds cycle through the three
kinds. A player's done flag is set when it dies and respawns and when its world ends after CAP
steps (4096, as in a grade), and the library then resets that world itself with its next seed, so
the observation after a world's last step is the first of a new world. step writes the new
observations, rewards, terminals and scores into these arrays in place. Run with /app/evaluator on
PYTHONPATH (as it is in this container) for runtime and config.
"""

import numpy as np
from runtime import library
from config import OBS
from config import ACTION_SIZES


class Vector:
    def __init__(self, count, seed):
        self.observations = np.zeros((count, OBS), np.float32)
        self.rewards = np.zeros(count, np.float32)
        self.terminals = np.zeros(count, np.float32)
        self.scores = np.zeros(count, np.float32)
        self.lib = library()
        self.handle = self.lib.task_vector(count, seed, self.observations.ctypes.data)
        if not self.handle:
            raise ValueError(
                "Native vector requires a positive agent count divisible by PLAYERS, at most 2048"
            )

    def step(self, actions):
        actions = np.ascontiguousarray(actions, dtype=np.int32)
        if (
            actions.shape != (len(self.rewards), len(ACTION_SIZES))
            or np.any(actions < 0)
            or np.any(actions >= ACTION_SIZES)
        ):
            raise ValueError(
                "Actions must be [agents, heads] with values inside ACTION_SIZES"
            )
        status = self.lib.task_step(
            self.handle,
            actions.ctypes.data,
            self.observations.ctypes.data,
            self.rewards.ctypes.data,
            self.terminals.ctypes.data,
            self.scores.ctypes.data,
        )

        if status:
            raise RuntimeError(f"Native vector step failed: {status}")

    def close(self):
        if self.handle:
            self.lib.task_close(self.handle)
            self.handle = None
