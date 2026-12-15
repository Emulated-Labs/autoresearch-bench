# Policy format

A policy is the folder `model/` with two files, `model.json` and `weights.bin`, which a grade reads
as data and plays with the evaluator's own C code (`evaluator/native.c`).

## The two files

`model.json` is a JSON object with exactly these four keys:

```
{"version": "nmmo3-v1", "hidden_size": 128, "num_layers": 2, "sha256": "<hex SHA-256 of weights.bin>"}
```

`hidden_size` is one of 32, 64, 128, 256 and 512, `num_layers` one of 1, 2 and 4, both JSON integers.

`weights.bin` is little-endian float32 with no header and no padding, the tensors one after
another in this order, each row-major as PyTorch stores an `nn.Linear` weight:

1. the encoder, `hidden_size` x 1707
2. the decoder, 27 x `hidden_size`: rows 0 to 25 are the action logits and row 26 the value
3. MinGRU layer 1, then layer 2 and so on, each 3 * `hidden_size` x `hidden_size`

Every weight is finite and at most 10000 in magnitude, and there are no biases. `export` and
`load` in `nmmo3/policy.py` write and read this format, and `evaluator/runtime.py` has every check
a grade makes.

## What the evaluator computes

Every step, for every player, with `x` the player's 1707 observation values (each byte of the
game's observation divided by 16):

```
h = W_enc x
for each layer l, with its state s_l (zero at the start):
    a, g, p = split(W_l h, 3)              # three blocks of hidden_size
    c(z) = z + 0.5 if z >= 0 else sigmoid(z)
    s_l = s_l + sigmoid(g) * (c(a) - s_l)
    h = sigmoid(p) * s_l + (1 - sigmoid(p)) * h
y = W_dec h                                # 26 logits, then the value
action = the index of the largest logit (the first one on a tie)
```

This is `mingru` and `linear` in `evaluator/pufferlib/puffernet.h`, in float32, with subnormal
numbers flushed to zero. A player's states are set to zero after every step at which its terminal
flag is set: when it dies and respawns, and at the end.
