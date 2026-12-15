# Policy format

A policy is the folder `model/` with two files, `model.json` and `weights.bin`, which a grade reads
as data and plays with the evaluator's own C code (`evaluator/native.c`).

## model.json

A JSON object with exactly these four keys, at most 4096 bytes:

```
{"version": "craftax-v1", "hidden_size": 128, "num_layers": 2, "sha256": "<sha256 of weights.bin>"}
```

`hidden_size` is one of 32, 64, 128, 256 and 512, and `num_layers` one of 1, 2 and 4, both as
JSON integers. `sha256` is the lower-case hex digest of `weights.bin`.

## weights.bin

Little-endian float32 values, with no header, in this order, each matrix row by row (output rows,
input columns), with H the hidden size and L the number of layers:

1. the encoder, H x 843
2. the decoder, 44 x H: rows 0 to 42 are the logits of the 43 actions and row 43 is the value
3. for each of the L layers in order, its projection, 3H x H

That is (843 + 44) H + 3 L H^2 floats, exactly. Every value must be finite and at most 1000 in
magnitude. No layer has a bias.

## The network

For an observation x (843 floats) and a layer state s_l (H floats, one per layer, zero at the
start of an episode), one step is

```
h = E x                                   the encoder
for each layer l:
    a, g, p = split(W_l h, 3)             a, g and p are rows 0..H-1, H..2H-1, 2H..3H-1 of W_l h
    c = a + 0.5 where a >= 0, sigmoid(a) where a < 0
    s_l = s_l + sigmoid(g) (c - s_l)      the new state of layer l
    h = sigmoid(p) s_l + (1 - sigmoid(p)) h
out = D h                                 out[0..42] are the logits, out[43] the value
```

The action is the index of the largest of the 43 logits (the first of them on a tie). The C
evaluator and PyTorch add in different orders, so their logits can differ in the last bits and
flip an argmax at a near tie. `task_logits` in the evaluator's library (`runtime.library()`) gives
the evaluator's own outputs for a sequence of observations.
