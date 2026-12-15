"""Snapshot / restore helpers for the hybrid `DynamicCache`.

Qwen3.5 alternates gated-delta (linear-attention) layers, whose cache is a
fixed-size recurrent state plus a short convolution window that the forward
updates IN PLACE, with full-attention layers, whose key/value cache grows
along the sequence and can be cropped. Rolling the model back after a
speculative verify therefore needs two different moves: restore cloned
copies of the recurrent/conv states, and crop the attention rows.

The naive session snapshots every recurrent state before each verify (a
full clone) and restores it on any partial acceptance. That is correct and
simple; it is also one of the things a faster design will want to avoid.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers.cache_utils import DynamicCache, LinearAttentionLayer


@dataclass
class CacheSnapshot:
    linear: dict[int, tuple[dict[int, torch.Tensor | None], dict[int, torch.Tensor | None]]]
    attention_lengths: dict[int, int]


def seq_length(cache: DynamicCache) -> int:
    """Sequence position of the cache, read from the first attention layer."""
    for layer in cache.layers:
        if not isinstance(layer, LinearAttentionLayer):
            return layer.get_seq_length()
    return 0


def snapshot(cache: DynamicCache) -> CacheSnapshot:
    linear = {}
    lengths = {}
    for idx, layer in enumerate(cache.layers):
        if isinstance(layer, LinearAttentionLayer):
            conv = {k: (v.clone() if v is not None else None) for k, v in layer.conv_states.items()}
            rec = {k: (v.clone() if v is not None else None) for k, v in layer.recurrent_states.items()}
            linear[idx] = (conv, rec)
        else:
            lengths[idx] = layer.get_seq_length()
    return CacheSnapshot(linear=linear, attention_lengths=lengths)


def restore(cache: DynamicCache, snap: CacheSnapshot) -> None:
    for idx, layer in enumerate(cache.layers):
        if isinstance(layer, LinearAttentionLayer):
            conv, rec = snap.linear[idx]
            for k, v in conv.items():
                if v is not None:
                    layer.conv_states[k].copy_(v)
            for k, v in rec.items():
                if v is not None:
                    layer.recurrent_states[k].copy_(v)
        else:
            excess = layer.get_seq_length() - snap.attention_lengths[idx]
            if excess > 0:
                layer.crop(-excess)
            elif excess < 0:
                raise RuntimeError(
                    f"attention cache for layer {idx} is shorter ({layer.get_seq_length()}) than "
                    f"its snapshot ({snap.attention_lengths[idx]}); cannot restore"
                )
