"""Check that the starter's PyTorch policy computes what the native evaluator computes. Run in the
agent's image, which has PyTorch (README.md, "Tests of the grader"):

    docker run --rm -v "$task/unit_tests:/unit_tests:ro" <agent image> python3 /unit_tests/check_parity.py

For each architecture the checks accept, it exports a random initialization with the starter, feeds
the same random observations step after step to policy.forward_eval and to the native task_logits,
and prints the largest difference of the 27 outputs and whether every argmax agrees. It exits with
status 1 if a difference exceeds 1e-4 or an argmax differs.
"""

import ctypes as C
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, "/app/nmmo3")
import policy  # noqa: E402
import runtime  # noqa: E402
from config import HIDDEN_SIZES, LAYERS, OBS  # noqa: E402

STEPS = 20


def worst(hidden: int, layers: int) -> tuple[float, bool]:
    with tempfile.TemporaryDirectory() as folder:
        torch.manual_seed(hidden + layers)
        policy.export(policy.make_policy(hidden, layers), folder)
        torch_policy = policy.load(folder)
        _, data, _ = runtime.submission(folder)
    observations = (np.random.default_rng(hidden * 10 + layers).integers(0, 256, (STEPS, OBS)) / 16).astype(np.float32)
    weights = (C.c_float * (len(data) // 4)).from_buffer_copy(data)
    native = np.zeros((STEPS, 27), np.float32)
    runtime.library().task_logits(weights, hidden, layers, observations.ctypes.data, STEPS, native.ctypes.data)
    state = torch_policy.initial_state(1, "cpu")
    rows = []
    with torch.no_grad():
        for step in range(STEPS):
            logits, value, state = torch_policy.forward_eval(torch.from_numpy(observations[step : step + 1]), state)
            rows.append(torch.cat([logits[0], value], -1)[0].numpy())
    reference = np.stack(rows)
    agree = bool((reference[:, :26].argmax(1) == native[:, :26].argmax(1)).all())
    return float(np.abs(reference - native).max()), agree


def main() -> int:
    failed = False
    for hidden in HIDDEN_SIZES:
        for layers in LAYERS:
            difference, agree = worst(hidden, layers)
            print(f"hidden {hidden}, {layers} layers: largest difference {difference:.3g}, argmax agrees: {agree}")
            failed |= difference > 1e-4 or not agree
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
