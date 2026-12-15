"""The fixed numbers of the game, the policy and the evaluation."""

OBS = 843  # floats in one observation
ACTION_SIZES = (43,)  # one head of 43 actions
PLAYERS = 1
CAP = 20000  # actions an episode may take
HIDDEN_SIZES = (32, 64, 128, 256, 512)
LAYERS = (1, 2, 4)
# Every weight is finite and at most this in magnitude. For any observation of at most 1000 in
# magnitude (the game keeps them at most 49.5, books / 2 with books clipped at 99), every value
# the network computes then stays below 3e37: the encoder's at most 843 * 1000 * 1000, each layer's at most 512 * 1000 times its input
# plus 0.5, and the decoder's 512 * 1000 times the last layer's. So its outputs are always finite.
WEIGHT_BOUND = 1000.0
FORMAT = "craftax-v1"  # model.json's "version"
BATCH = 16  # episodes the evaluator plays together, in the order of the bank
WORKERS = 8  # batches played at the same time
# The evaluation of a grade (the public and the held-out bank together) may take this long. It is
# several times the longest an evaluation can take on the grading machine (README.md).
EVALUATION_SECONDS = 1800
