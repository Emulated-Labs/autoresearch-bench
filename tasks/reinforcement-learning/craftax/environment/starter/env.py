"""The batched Full Craftax environment, over the evaluator's own C library (build/libtask.so).

    from env import Vector

    worlds = Vector(count, seed)       # count fresh worlds, a multiple of PLAYERS, at most 2048
    worlds.observations                # [count, OBS] float32, the current observations
    worlds.step(actions)               # actions: [count, len(ACTION_SIZES)] int32
    worlds.rewards, worlds.terminals   # [count] float32, the reward and done flag of the last step
    worlds.scores                      # [count] float32, each world's achievement score at that step
    worlds.close()

Making a Vector makes and resets the worlds: task_vector hashes seed into one world seed per
world. The library resets a world itself when its episode ends, with the next seed, so the
observation after a done is the first of a new world. step writes the new observations, rewards, terminals and scores into these arrays in place.
Run with /app/evaluator on PYTHONPATH (as it is in this container) for runtime and config.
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
