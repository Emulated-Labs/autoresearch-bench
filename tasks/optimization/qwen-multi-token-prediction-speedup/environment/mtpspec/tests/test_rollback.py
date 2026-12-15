"""Cache snapshot/restore is exact: a verify + rollback leaves the model in
the same state as never having run the verify."""

from __future__ import annotations

import torch

from mtpspec import cache as cache_utils

from conftest import PROMPTS


def test_snapshot_restore_roundtrip(target):
    seed = target.encode(PROMPTS[0])
    cache = target.new_cache()
    out = target.forward(target.tensor(seed), cache)
    baseline_next = int(out.logits[0, -1].argmax())

    snap = cache_utils.snapshot(cache)
    base_len = cache_utils.seq_length(cache)

    # Run a junk block through the cache, then restore.
    junk = target.tensor([5, 7, 11, 13])
    target.forward(junk, cache)
    assert cache_utils.seq_length(cache) == base_len + 4
    cache_utils.restore(cache, snap)
    assert cache_utils.seq_length(cache) == base_len

    # The restored state must continue exactly as the unpolluted state would.
    out2 = target.forward(target.tensor([baseline_next]), cache)
    fresh = target.new_cache()
    target.forward(target.tensor(seed), fresh)
    out3 = target.forward(target.tensor([baseline_next]), fresh)
    assert torch.equal(out2.logits, out3.logits)
