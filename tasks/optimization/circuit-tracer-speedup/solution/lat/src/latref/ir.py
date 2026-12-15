"""IR for the linearized attribution tracer.

Captures a `(model, prompt)` pair as a prompt-specific snapshot of the model as
a deterministic linear operator on the residual stream. With it, forward is a
plain matmul sequence and backward is its transpose: no autograd, no model
hooks during execution.

Layout decisions:

- Frozen dataclasses throughout. To rebuild, call ``linearize`` again.
- ``LinearizedAttention`` / ``LinearizedMLP`` split per-layer state by purpose
  (attention vs. MLP) so functions that touch one path can't accidentally reach
  into the other.
- Active features in ``LinearizedMLP`` are sorted by ``active_positions``,
  enabling contiguous ``narrow(0, start, length)`` slices in backward (zero
  allocation, one fewer dispatch per position-group per call). The
  ``position_groups`` field carries the precomputed groupings. CUDA fast
  paths also consume the tensorized ``group_*`` mirrors, when present.
- Q/K weights are deliberately absent from attention: the pattern is frozen at
  snapshot time, so Q/K are never used downstream.
- ``__post_init__`` validates shape consistency where it can fail loudly.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class NormSnapshot:
    """One Norm operation's prompt-specific state plus its learned parameters.

    For LayerNorm: ``out = (x - mean) / scale * gamma + beta``.
    For RMSNorm:   ``out = x / scale * gamma``.

    ``scale`` and ``mean`` are per-position values captured at forward time.
    ``scale`` is the divisor (``sqrt(var + eps)`` for LayerNorm,
    ``sqrt(mean(x^2) + eps)`` for RMSNorm). ``gamma`` and (when present)
    ``beta`` are the learned per-channel parameters.
    """

    scale: torch.Tensor  # [n_pos]
    gamma: torch.Tensor  # [d_model]
    mean: torch.Tensor | None  # [n_pos] for LayerNorm, None for RMSNorm
    beta: torch.Tensor | None  # [d_model] for LayerNorm with bias

    @property
    def has_mean_centering(self) -> bool:
        return self.mean is not None


@dataclass(frozen=True)
class LinearizedAttention:
    """Attention path for one layer, post-linearization.

    Q/K weights are deliberately omitted: the pattern is frozen, so Q/K are
    never used downstream. We carry only what forward + backward need.

    GQA layout: ``W_V`` and ``b_V`` are stored per *KV head*, with
    ``n_kv_groups = n_heads // n_kv_heads`` recording how many query heads
    share each KV head (query head ``h`` reads KV head ``h // n_kv_groups``,
    the ``repeat_interleave`` convention TransformerLens uses). MHA is the
    ``n_kv_groups == 1`` special case. Storing the deduplicated weights:
    instead of the query-head-expanded tensor TL's ``W_V`` property hands
    out: divides the V-projection GEMM (half the dominant FLOPs of the
    backward sweep) and its memory by the group count, exactly.

    ``W_V_flat`` is ``W_V`` re-laid-out as a single ``[n_kv_heads * d_head,
    d_model]`` GEMM operand, precomputed at linearize time. As einsums over
    the head-major ``W_V`` the V-side projections cost a transpose-copy per
    call; against the flat layout they are one clean GEMM. (``W_O`` needs no
    mirror: its ``[n_heads, d_head, d_model]`` layout reshapes to a GEMM
    operand as a free view.) Optional so hand-built IRs keep working:
    primitives fall back to the einsum path when absent.
    """

    pattern: torch.Tensor  # [n_heads, n_pos, n_pos]
    W_V: torch.Tensor  # [n_kv_heads, d_model, d_head]
    W_O: torch.Tensor  # [n_heads, d_head, d_model]
    b_V: torch.Tensor | None  # [n_kv_heads, d_head]
    b_O: torch.Tensor | None  # [d_model]
    pre_norm: NormSnapshot
    is_causal: bool = False
    W_V_flat: torch.Tensor | None = None  # [n_kv_heads * d_head, d_model]
    n_kv_groups: int = 1  # query heads per KV head (1 = MHA)

    def __post_init__(self) -> None:
        if self.W_V.shape[0] * self.n_kv_groups != self.W_O.shape[0]:
            raise ValueError(
                f"W_V has {self.W_V.shape[0]} KV heads x n_kv_groups={self.n_kv_groups}, "
                f"which does not cover W_O's {self.W_O.shape[0]} query heads"
            )


@dataclass(frozen=True)
class LinearizedMLP:
    """MLP path for one layer, post-linearization.

    Only ACTIVE transcoder features are carried: inactive features have zero
    gradient and never enter the IR. ``d_transcoder`` records the full
    feature-space width (the transcoder dictionary size), so a sparse
    activation cache built from this layer (``PromptActivations.from_ir``) can
    size dense feature vectors without reloading the transcoder.

    Layout invariant: ``active_positions``, ``active_feature_idx``,
    ``active_activations``, ``b_enc_active``, ``W_enc_active``, and
    ``W_dec_active`` are all sorted by ``active_positions`` (ascending). Each
    entry in ``position_groups`` therefore maps to a contiguous slice
    ``active_*[start : start + length]``, so backward can use
    ``W_dec_active.narrow(0, start, length)`` (a view, no allocation) instead
    of ``index_select``.
    """

    active_positions: torch.Tensor  # [n_active]  long, sorted ascending
    active_feature_idx: torch.Tensor  # [n_active]  long
    active_activations: torch.Tensor  # [n_active]  float
    W_enc_active: torch.Tensor  # [n_active, d_model]
    W_dec_active: torch.Tensor  # [n_active, d_model]
    b_enc_active: torch.Tensor  # [n_active]
    b_dec: torch.Tensor  # [d_model]
    d_transcoder: int  # full transcoder feature-space width (n_features), not n_active
    pre_norm: NormSnapshot
    error_vec: torch.Tensor  # [n_pos, d_model]

    # Tuple of (position, start, length) entries: features at ``position`` live
    # at ``active_*[start : start + length]``. Sum of ``length`` equals
    # ``n_active``. Precomputed at linearize time so the backward hot loop
    # iterates without `unique().tolist()` syncs.
    position_groups: tuple[tuple[int, int, int], ...]

    # Tensor mirrors of ``position_groups``. Optional so hand-built test
    # fixtures and older serialized IRs can still construct this dataclass;
    # the CUDA grouped-GEMM path requires all three and otherwise falls back
    # to the reference per-position PyTorch loop.
    group_positions: torch.Tensor | None = None  # [n_groups] long
    group_starts: torch.Tensor | None = None  # [n_groups] long
    group_lengths: torch.Tensor | None = None  # [n_groups] long

    def __post_init__(self) -> None:
        n_active = self.active_positions.shape[0]

        for name in ("active_feature_idx", "active_activations", "b_enc_active"):
            t = getattr(self, name)
            if t.shape != (n_active,):
                raise ValueError(f"{name} has shape {tuple(t.shape)}, expected ({n_active},)")

        for name in ("W_enc_active", "W_dec_active"):
            t = getattr(self, name)
            if t.shape[0] != n_active:
                raise ValueError(f"{name} first dim is {t.shape[0]}, expected {n_active}")

        total_in_groups = sum(length for _, _, length in self.position_groups)
        if total_in_groups != n_active:
            raise ValueError(
                f"position_groups cover {total_in_groups} features, expected {n_active}"
            )

        group_tensors = (self.group_positions, self.group_starts, self.group_lengths)
        if any(t is None for t in group_tensors):
            if not all(t is None for t in group_tensors):
                raise ValueError(
                    "group_positions, group_starts, and group_lengths must be all set or all None"
                )
            return

        n_groups = len(self.position_groups)
        for name in ("group_positions", "group_starts", "group_lengths"):
            t = getattr(self, name)
            assert isinstance(t, torch.Tensor)
            if t.shape != (n_groups,):
                raise ValueError(f"{name} has shape {tuple(t.shape)}, expected ({n_groups},)")
            if t.dtype != torch.long:
                raise ValueError(f"{name} must have dtype torch.long; got {t.dtype}")
            if t.device != self.active_positions.device:
                raise ValueError(
                    f"{name} device {t.device} != active_positions device "
                    f"{self.active_positions.device}"
                )

    @property
    def n_active(self) -> int:
        return self.active_positions.shape[0]


@dataclass(frozen=True)
class LinearizedLayer:
    """One linearized transformer block: attention path + MLP path."""

    layer_idx: int
    attention: LinearizedAttention
    mlp: LinearizedMLP


@dataclass(frozen=True)
class LinearizedAttribution:
    """Top-level IR for one ``(model, prompt)`` pair.

    ``resid_0 = embed(tokens) + pos_embed`` already summed: the value at layer
    0's residual stream input.

    ``embed_vecs = W_E[tokens]`` without positional addition: the direction
    tagged as "token contribution" in attribution. For RoPE models
    ``embed_vecs == resid_0``; for absolute-positional models they differ by
    ``pos_embed``. Attribution backward contracts with ``embed_vecs``.

    ``logits`` are captured during the linearize forward so target selection
    doesn't need to re-run ``forward(ir)`` later.
    """

    input_tokens: torch.Tensor  # [n_pos]
    resid_0: torch.Tensor  # [n_pos, d_model]
    embed_vecs: torch.Tensor  # [n_pos, d_model]
    layers: tuple[LinearizedLayer, ...]
    final_norm: NormSnapshot
    W_unembed: torch.Tensor  # [d_model, d_vocab]
    b_unembed: torch.Tensor | None  # [d_vocab]
    logits: torch.Tensor  # [n_pos, d_vocab]

    def __post_init__(self) -> None:
        n_pos = self.input_tokens.shape[0]
        if self.resid_0.shape[0] != n_pos:
            raise ValueError(f"resid_0 n_pos={self.resid_0.shape[0]} != input_tokens n_pos={n_pos}")
        if self.embed_vecs.shape != self.resid_0.shape:
            raise ValueError(
                f"embed_vecs shape {tuple(self.embed_vecs.shape)} "
                f"!= resid_0 shape {tuple(self.resid_0.shape)}"
            )

        d_model = self.resid_0.shape[-1]
        for i, layer in enumerate(self.layers):
            if layer.mlp.error_vec.shape != (n_pos, d_model):
                raise ValueError(
                    f"layer {i}: mlp.error_vec shape "
                    f"{tuple(layer.mlp.error_vec.shape)} "
                    f"does not match (n_pos={n_pos}, d_model={d_model})"
                )

    @property
    def n_pos(self) -> int:
        return self.input_tokens.shape[0]

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def d_model(self) -> int:
        return self.resid_0.shape[-1]

    @property
    def total_active_features(self) -> int:
        return sum(layer.mlp.n_active for layer in self.layers)
