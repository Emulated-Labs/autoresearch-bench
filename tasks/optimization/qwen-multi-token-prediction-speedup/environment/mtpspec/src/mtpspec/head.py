"""The multi-token-prediction (MTP) head.

Qwen3.5 ships, inside the main checkpoint under `mtp.*`, a small draft
network: two RMSNorms, one fusion projection `fc` (2H -> H), a single
full-attention decoder layer with its own KV cache, and a final RMSNorm. It
shares the backbone's token embedding and `lm_head`. Given the backbone's
post-norm hidden state at position t and the token emitted at t+1 it
proposes the token at t+2; chaining its own output hidden through the same
layer (with the same small cache) proposes t+3, t+4, ...

    fused  = fc(cat[pre_fc_norm_embedding(embed(next_token)),
                    pre_fc_norm_hidden(hidden_t)])
    h      = decoder_layer(fused, cache)
    h      = norm(h)
    logits = lm_head(h)            # draft = argmax

The head only proposes. The backbone verifies every proposal, so nothing in
this file can change an emitted token -- it can only change how often the
proposals are right, and therefore how fast decoding is.
"""

from __future__ import annotations

import copy
import json
import os
import struct
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
)

from .model import TargetModel

# The 15 tensors of a one-layer head, by their bare names (the checkpoint
# stores them under the `mtp.` prefix).
HEAD_TENSOR_NAMES: tuple[str, ...] = (
    "fc.weight",
    "layers.0.input_layernorm.weight",
    "layers.0.mlp.down_proj.weight",
    "layers.0.mlp.gate_proj.weight",
    "layers.0.mlp.up_proj.weight",
    "layers.0.post_attention_layernorm.weight",
    "layers.0.self_attn.k_norm.weight",
    "layers.0.self_attn.k_proj.weight",
    "layers.0.self_attn.o_proj.weight",
    "layers.0.self_attn.q_norm.weight",
    "layers.0.self_attn.q_proj.weight",
    "layers.0.self_attn.v_proj.weight",
    "norm.weight",
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
)
CHECKPOINT_PREFIX = "mtp."


def head_config_from(target: TargetModel):
    """A one-layer, full-attention copy of the backbone's text config, using
    the same attention implementation the loaded backbone dispatches."""
    cfg = copy.deepcopy(target.text_config)
    cfg.num_hidden_layers = 1
    cfg.layer_types = ["full_attention"]
    cfg._attn_implementation = target.model.model.config._attn_implementation
    return cfg


class MTPHead(nn.Module):
    def __init__(self, target: TargetModel):
        super().__init__()
        cfg = head_config_from(target)
        if getattr(cfg, "mtp_num_hidden_layers", 1) != 1:
            raise ValueError("only one-layer MTP heads are supported")
        self.config = cfg
        hidden = cfg.hidden_size
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(hidden, eps=cfg.rms_norm_eps)
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(hidden, eps=cfg.rms_norm_eps)
        self.fc = nn.Linear(hidden * 2, hidden, bias=False)
        self.layers = nn.ModuleList([Qwen3_5DecoderLayer(cfg, layer_idx=0)])
        self.norm = Qwen3_5RMSNorm(hidden, eps=cfg.rms_norm_eps)
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(config=cfg)
        # The token embedding and lm_head are the backbone's (shared, not
        # parameters of the head); keep a plain reference so they are neither
        # registered as submodules nor moved/cast by this module.
        object.__setattr__(self, "_target", target)
        self.to(device=target.device, dtype=target.dtype)
        self.eval()

    @property
    def _embed_tokens(self) -> nn.Embedding:
        return self._target.embed_tokens

    @property
    def _lm_head(self) -> nn.Linear:
        return self._target.lm_head

    # -- loading -----------------------------------------------------------

    @classmethod
    def from_checkpoint(cls, target: TargetModel) -> "MTPHead":
        """Load the head shipped inside the backbone checkpoint (`mtp.*`)."""
        tensors = read_checkpoint_head_tensors(target.model_dir)
        head = cls(target)
        head.load_tensors(tensors)
        return head

    @classmethod
    def from_tensors(cls, target: TargetModel, tensors: dict[str, torch.Tensor]) -> "MTPHead":
        head = cls(target)
        head.load_tensors(tensors)
        return head

    def load_tensors(self, tensors: dict[str, torch.Tensor]) -> None:
        names = set(tensors)
        expected = set(HEAD_TENSOR_NAMES)
        if names != expected:
            missing = sorted(expected - names)
            extra = sorted(names - expected)
            raise ValueError(f"MTP head tensors mismatch: missing={missing} extra={extra}")
        state = self.state_dict()
        for name, tensor in tensors.items():
            if tuple(state[name].shape) != tuple(tensor.shape):
                raise ValueError(
                    f"MTP head tensor {name} has shape {tuple(tensor.shape)}, expected {tuple(state[name].shape)}"
                )
        self.load_state_dict({k: v.to(device=state[k].device, dtype=state[k].dtype) for k, v in tensors.items()}, strict=True)

    # -- cache ---------------------------------------------------------------

    def new_cache(self) -> DynamicCache:
        return DynamicCache(config=self.config)

    # -- forward -------------------------------------------------------------

    @torch.no_grad()
    def forward(self, hidden: torch.Tensor, next_tokens: torch.Tensor, cache: DynamicCache
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """`hidden` `[1, L, H]` (backbone post-norm hidden, or this head's own
        previous output for chained drafts), `next_tokens` `[1, L]`. Returns
        `(logits [1, L, V] float32, head_hidden [1, L, H])`, appending L
        positions to `cache`."""
        embeds = self._embed_tokens(next_tokens)
        fused = self.fc(torch.cat([self.pre_fc_norm_embedding(embeds), self.pre_fc_norm_hidden(hidden)], dim=-1))
        past = cache.get_seq_length()
        length = fused.shape[1]
        positions = torch.arange(past, past + length, device=fused.device)
        position_ids = positions.view(1, 1, -1).expand(4, fused.shape[0], -1)
        text_position_ids = position_ids[0]
        rope_position_ids = position_ids[1:]
        mask = create_causal_mask(
            config=self.config,
            inputs_embeds=fused,
            attention_mask=None,
            past_key_values=cache,
            position_ids=text_position_ids,
        )
        position_embeddings = self.rotary_emb(fused, rope_position_ids)
        h = fused
        for layer in self.layers:
            h = layer(
                h,
                position_embeddings=position_embeddings,
                attention_mask=mask,
                position_ids=text_position_ids,
                past_key_values=cache,
                use_cache=True,
            )
        h = self.norm(h)
        logits = self._lm_head(h).float()
        return logits, h


# -- reading head tensors ---------------------------------------------------

def read_checkpoint_head_tensors(model_dir: str | os.PathLike) -> dict[str, torch.Tensor]:
    """Read only the `mtp.*` tensors out of the checkpoint shards (the
    backbone loader ignores them)."""
    model_dir = Path(model_dir)
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    shards: dict[str, list[str]] = {}
    for name, shard in index["weight_map"].items():
        if name.startswith(CHECKPOINT_PREFIX):
            shards.setdefault(shard, []).append(name)
    out: dict[str, torch.Tensor] = {}
    for shard, names in shards.items():
        with safe_open(model_dir / shard, framework="pt", device="cpu") as fh:
            for name in names:
                out[name[len(CHECKPOINT_PREFIX):]] = fh.get_tensor(name)
    return out


def read_safetensors_dir(path: str | os.PathLike) -> dict[str, torch.Tensor]:
    """Read every tensor of every `*.safetensors` file under `path` (an
    in-branch replacement head). Names may be bare or `mtp.`-prefixed."""
    out: dict[str, torch.Tensor] = {}
    for file in sorted(Path(path).glob("*.safetensors")):
        with safe_open(file, framework="pt", device="cpu") as fh:
            for name in fh.keys():
                bare = name[len(CHECKPOINT_PREFIX):] if name.startswith(CHECKPOINT_PREFIX) else name
                if bare in out:
                    raise ValueError(f"duplicate head tensor {bare} across files under {path}")
                out[bare] = fh.get_tensor(name)
    return out


def safetensors_header(path: str | os.PathLike) -> dict:
    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        return json.loads(fh.read(n))
