"""Checks of the contract in environment/README.md, run in the agent's image:

    docker run --rm -v $PWD/unit_tests:/unit_tests:ro <agent image> python3 /unit_tests/test_agent_image.py

1. The starter's PyTorch network and the evaluator's C network (task_logits) give the same
   outputs, to float32 rounding, for a sequence of real observations, so the export layout and
   the equations of the README are the ones the evaluator runs.
2. Observations stay within 1000 in magnitude over many random-action episodes, which the weight
   bound's guarantee of finite outputs assumes (evaluator/config.py, WEIGHT_BOUND). They were at
   most 1.0 when measured.
3. Weights of +-1000 everywhere, the largest network, give finite outputs on those observations.
"""

import ctypes as C
import sys

import numpy as np
import torch

sys.path.insert(0, "/app/starter")
import runtime  # noqa: E402
from config import ACTION_SIZES, OBS  # noqa: E402
from policy import make_policy  # noqa: E402
from env import Vector  # noqa: E402

LOGITS = sum(ACTION_SIZES) + 1


def observations(worlds=256, steps=3000, seed=7):
    """Observations of random-action play in fresh worlds, and the largest magnitude seen."""
    rng = np.random.default_rng(seed)
    env = Vector(worlds, seed)
    largest, kept = 0.0, []
    for t in range(steps):
        largest = max(largest, float(np.abs(env.observations).max()))
        if t % 10 == 0:
            kept.append(env.observations[0].copy())
        env.step(rng.integers(0, ACTION_SIZES[0], size=(worlds, 1)))
    env.close()
    return np.stack(kept), largest


def native_outputs(weights, hidden, layers, obs):
    lib = runtime.library()
    out = np.zeros((len(obs), LOGITS), np.float32)
    w = np.ascontiguousarray(weights, np.float32)
    o = np.ascontiguousarray(obs, np.float32)
    lib.task_logits(w.ctypes.data, hidden, layers, o.ctypes.data, len(obs), out.ctypes.data)
    return out


def flat_weights(policy):
    tensors = [policy.encoder.encoder.weight, policy.decoder.linear.weight]
    tensors += [layer.weight for layer in policy.network.layers]
    return np.concatenate([t.detach().numpy().astype(np.float32).ravel() for t in tensors])


def main():
    obs, largest = observations()
    print(f"largest observation magnitude: {largest}")
    assert largest <= 1000, largest

    torch.manual_seed(0)
    for hidden, layers in ((32, 1), (128, 2), (512, 4)):
        policy = make_policy(hidden, layers)
        state = policy.initial_state(1, "cpu")
        rows = []
        with torch.no_grad():
            for x in obs:
                logits, value, state = policy.forward_eval(torch.from_numpy(x)[None], state)
                rows.append(torch.cat([logits[0], value], dim=-1)[0].numpy())
        torch_out = np.stack(rows)
        native = native_outputs(flat_weights(policy), hidden, layers, obs)
        gap = float(np.abs(torch_out - native).max() / (np.abs(torch_out).max() + 1e-12))
        agree = float((torch_out[:, :-1].argmax(1) == native[:, :-1].argmax(1)).mean())
        print(f"hidden {hidden} layers {layers}: largest relative gap {gap:.2e}, argmax agrees on {agree:.3f}")
        assert gap < 1e-4, gap

    n = runtime.weight_count(512, 4)
    extreme = np.where(np.random.default_rng(1).random(n) < 0.5, -1000.0, 1000.0).astype(np.float32)
    out = native_outputs(extreme, 512, 4, obs)
    print(f"weights of +-1000: largest output magnitude {float(np.abs(out).max()):.3e}")
    assert np.isfinite(out).all()
    print("ok")


if __name__ == "__main__":
    main()
