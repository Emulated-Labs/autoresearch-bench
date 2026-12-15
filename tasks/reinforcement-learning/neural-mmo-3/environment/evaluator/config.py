"""The game's dimensions and the policy architectures a grade accepts."""

OBS = 1707  # observation values per player per step
ACTION_SIZES = (26,)  # one action head with 26 actions
PLAYERS = 64  # players in one world
CAP = 4096  # steps in one episode
HIDDEN_SIZES = (32, 64, 128, 256, 512)
LAYERS = (1, 2, 4)
