"""circuit-tracer behind the prepare / attribute_fast interface: the baseline every library is
measured against, measured by the same code.

    python3 /app/benchmark/run.py --baseline

It calls circuit-tracer's `attribute` on the model as it is handed over (bf16, transcoders loaded
lazily) with its default settings and no feature cap, at batch size 128: circuit-tracer's default
of 512 is slower on this model and fills the GPU. Its phase times come from circuit-tracer's own log
lines (phases.py).
"""

from __future__ import annotations

from typing import Any

import torch

BATCH_SIZE = 128


def prepare(model: Any) -> Any:
    return model


def attribute_fast(
    handle: Any,
    prompt: str | torch.Tensor | list[int],
    *,
    max_n_logits: int = 10,
    desired_logit_prob: float = 0.95,
) -> Any:
    from circuit_tracer import attribute

    return attribute(
        prompt=prompt,
        model=handle,
        max_n_logits=max_n_logits,
        desired_logit_prob=desired_logit_prob,
        batch_size=BATCH_SIZE,
        verbose=False,
    )
