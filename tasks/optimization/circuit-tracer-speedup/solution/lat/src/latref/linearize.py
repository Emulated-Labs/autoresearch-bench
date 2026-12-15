"""Build the linearized IR from an ``(AttributionModel, prompt)`` pair.

One forward pass through the transformer under hooks, capturing the structural
quantities the IR carries. The resulting ``LinearizedAttribution`` is
sufficient to re-execute the model as a linear operator on the residual
stream: primitives use it for forward, attribution for backward.

This module is the only place lat reads a ``HookedTransformer``-shaped model.
Downstream code consumes only the IR.

PLT only. Cross-layer transcoders aren't supported: the IR doesn't represent
per-feature decoder destinations across layers.
"""

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch
from tqdm import tqdm
from transformer_lens import HookedTransformer

from latref.ir import (
    LinearizedAttention,
    LinearizedAttribution,
    LinearizedLayer,
    LinearizedMLP,
    NormSnapshot,
)

log = logging.getLogger(__name__)

# Sentinel that means "no positions to filter". ``encode_sparse`` accepts a
# slice, and ``slice(0, 0)`` is the empty range -> nothing is zeroed.
_EMPTY_SLICE = slice(0, 0)


# --- Public types -----------------------------------------------------------


@runtime_checkable
class Transcoder(Protocol):
    """The interface that a per-layer transcoder must satisfy.

    ``circuit_tracer.transcoder.single_layer_transcoder.SingleLayerTranscoder``
    matches this Protocol by accident: passing one directly works without an
    adapter. The underscore on ``_get_decoder_vectors`` mirrors upstream's
    naming; depending on a private name here is pragmatic interop, not
    aspiration.
    """

    d_model: int
    b_enc: torch.Tensor  # [d_transcoder]
    b_dec: torch.Tensor  # [d_model]

    def encode_sparse(
        self, mlp_in: torch.Tensor, *, zero_positions: slice
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(sparse_acts, active_encoder_rows)``.

        ``sparse_acts`` is a sparse COO tensor with indices ``(position,
        feature_idx)`` and values equal to post-activation magnitudes.
        ``active_encoder_rows`` is a dense ``[n_active, d_model]`` tensor of
        the encoder rows for the features that fired.
        """
        ...

    def _get_decoder_vectors(self, feature_idx: torch.Tensor) -> torch.Tensor:
        """Returns ``[n_active, d_model]`` decoder rows for the given indices."""
        ...


@dataclass(frozen=True)
class AttributionModel:
    """The three things that always travel together when running attribution.

    Bundling them avoids the awkward two-arg API of passing model and
    transcoders separately: in real use they're always loaded as one piece
    (e.g. ``circuit_tracer.ReplacementModel.from_pretrained`` returns a single
    object that IS-A ``HookedTransformer`` and ALSO carries transcoders).

    For users loading via ``circuit_tracer``::

        rm = ReplacementModel.from_pretrained(
            "Qwen/Qwen3-4B",
            "mwhanna/qwen3-4b-transcoders",
            dtype=torch.bfloat16,
            lazy_encoder=True,
            lazy_decoder=True,
        )
        model = AttributionModel.from_circuit_tracer(rm)

    For users loading manually, construct the dataclass directly. The
    ``lazy_encoder``/``lazy_decoder`` flags belong to the transcoder loader,
    not here: lat works with either lazy or eager transcoders transparently.
    """

    transformer: HookedTransformer
    transcoders: Sequence[Transcoder]
    zero_positions: slice | None = None

    @classmethod
    def from_circuit_tracer(cls, replacement_model: Any) -> "AttributionModel":
        """Adapt a ``circuit_tracer`` ReplacementModel into this dataclass.

        Lazy-walks ``replacement_model.transcoders`` to materialize a
        ``list[Transcoder]``: upstream stores them in a ``TranscoderSet``
        that supports ``[layer_idx]`` access. ``circuit_tracer`` is imported
        only when this method is called; the rest of ``latref`` never imports it.
        """
        n_layers = replacement_model.cfg.n_layers
        transcoders = [replacement_model.transcoders[i] for i in range(n_layers)]
        return cls(
            transformer=replacement_model,
            transcoders=transcoders,
            zero_positions=getattr(replacement_model, "zero_positions", None),
        )


# --- Entry point ------------------------------------------------------------


def linearize(
    model: AttributionModel,
    prompt: str | torch.Tensor | list[int],
    *,
    show_progress: bool = True,
    min_activation_threshold: float = 0.0,
) -> LinearizedAttribution:
    """Snapshot ``model`` on ``prompt`` as a ``LinearizedAttribution``.

    Args:
        model: ``AttributionModel`` bundle (transformer + transcoders +
            ``zero_positions``).
        prompt: a string, ``list[int]`` of token ids, or 1-D token tensor.
        show_progress: stream a tqdm bar over the per-layer extraction loop.
            On Qwen3-4B linearize takes ~5s; without the bar the call looks
            like a silent hang. Set ``False`` for non-interactive contexts.
        min_activation_threshold: drop transcoder features whose activation
            magnitude is strictly below this threshold before they enter the
            IR. ``0.0`` (default) keeps every firing feature. Dropped
            features' contributions are absorbed into ``error_vec``, so the
            decomposition ``reconstruction + error_vec == mlp_out`` still
            holds: only the split between "feature" and "error" shifts.
            Filtering at the encoder lets the lazy decoder fetch read fewer
            rows and shrinks ``total_active`` (the column dimension of the
            attribution edge matrix) at the cost of attributing fewer
            features.

    Returns:
        Prompt-specific IR ready for forward / backward execution. The IR is
        *faithful* if ``model.zero_positions is None`` and
        ``min_activation_threshold == 0.0`` (every feature the model actually
        fires is captured and ``forward(ir)`` reproduces model output);
        otherwise the IR matches attribution conventions for BOS /
        chat-template handling and any user-requested feature filtering.

    Raises:
        ValueError: if ``min_activation_threshold`` is negative.
    """
    if min_activation_threshold < 0.0:
        raise ValueError(
            f"min_activation_threshold must be non-negative; got {min_activation_threshold}"
        )

    transformer = model.transformer
    transcoders = model.transcoders
    zero_positions = model.zero_positions if model.zero_positions is not None else _EMPTY_SLICE

    tokens = _ensure_tokenized(transformer, prompt)
    n_pos = int(tokens.shape[-1])
    n_layers = transformer.cfg.n_layers

    log.info(
        "linearize: forward pass with structural cache (n_pos=%d, n_layers=%d)", n_pos, n_layers
    )
    t0 = time.perf_counter()
    logits, cache = _run_with_structural_cache(transformer, tokens)
    log.info("linearize: forward pass done in %.2fs", time.perf_counter() - t0)

    # Single-dtype IR. TL keeps LN gamma/scale and the softmax pattern in fp32
    # for numerical stability even on bf16 models, but mixed-dtype einsums
    # fail in the primitives. Cast every snapshot tensor to the residual
    # stream's dtype so the forward + backward chain stays single-precision.
    dtype = cache["blocks.0.hook_resid_pre"].dtype
    is_causal_attention = _is_causal_transformer(transformer)

    layer_iter = tqdm(range(n_layers), desc="linearize layers", disable=not show_progress)
    layers = tuple(
        _linearize_layer(
            transformer,
            transcoders[i],
            i,
            cache,
            dtype,
            zero_positions,
            min_activation_threshold,
            is_causal_attention,
        )
        for i in layer_iter
    )

    return LinearizedAttribution(
        input_tokens=tokens.detach(),
        resid_0=cache["blocks.0.hook_resid_pre"].squeeze(0).detach().to(dtype),
        embed_vecs=cache["hook_embed"].squeeze(0).detach().to(dtype),
        layers=layers,
        final_norm=_snapshot_final_norm(transformer, cache, dtype),
        W_unembed=transformer.unembed.W_U.detach().to(dtype),
        b_unembed=_optional(transformer.unembed, "b_U", dtype),
        logits=logits.squeeze(0).detach().to(dtype),
    )


# --- Tokenization + structural cache ----------------------------------------


def _ensure_tokenized(
    transformer: HookedTransformer, prompt: str | torch.Tensor | list[int]
) -> torch.Tensor:
    """Coerce prompt to a 1-D token tensor with a special token at position 0.

    Mirrors ``circuit_tracer.replacement_model.TransformerLensReplacementModel
    .ensure_tokenized`` so that ``latref.linearize`` and ``circuit_tracer.attribute``
    see identical token sequences on the same prompt.

    The first-position-special-token convention exists because the position-0
    residual in transformers tends to have unusually high norm and lots of
    spuriously-active features; prepending a special token shifts the
    artifacts off positions the user cares about. Attribution treats the
    prepended token specially (``zero_positions`` on the ``AttributionModel``
    typically masks it).

    Behavior:
      - ``str``: tokenize raw (``add_special_tokens=False``); if the first
        token isn't already a special token, prepend the first available
        BOS / PAD / EOS / any-special-id.
      - ``list[int]`` / ``torch.Tensor``: assumed pre-tokenized; the same
        prepend-if-missing rule applies.
    """
    device = transformer.W_E.device
    tokenizer = transformer.tokenizer
    if tokenizer is None:
        raise RuntimeError("transformer has no tokenizer; cannot tokenize prompt")

    if isinstance(prompt, str):
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        tokens = encoded.input_ids.squeeze(0)
    elif isinstance(prompt, list):
        tokens = torch.tensor(prompt, dtype=torch.long)
    else:
        tokens = prompt.squeeze()

    if tokens.ndim > 1:
        raise ValueError(
            f"prompt tensor must be 1-D after squeeze; got shape {tuple(tokens.shape)}"
        )
    tokens = tokens.to(device)

    if tokens.numel() > 0 and int(tokens[0].item()) in set(tokenizer.all_special_ids):
        return tokens

    # Prepend the first available special token to avoid position-0 artifacts.
    candidates = [
        tokenizer.bos_token_id,
        tokenizer.pad_token_id,
        tokenizer.eos_token_id,
        *tokenizer.all_special_ids,
    ]
    bos = next((c for c in candidates if c is not None), None)
    if bos is None:
        return tokens
    return torch.cat([torch.tensor([bos], dtype=tokens.dtype, device=device), tokens])


_PER_LAYER_HOOK_SUFFIXES = (
    "attn.hook_pattern",
    "ln1.hook_scale",
    "ln2.hook_scale",
    "hook_resid_pre",
    "hook_resid_mid",
    "hook_resid_post",
    "mlp.hook_in",
    "mlp.hook_out",
)
_GLOBAL_HOOK_NAMES = frozenset({"ln_final.hook_scale", "hook_embed"})


def _run_with_structural_cache(
    transformer: HookedTransformer, tokens: torch.Tensor
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Single forward pass under hooks; return ``(logits, cache)``.

    Logits are captured so ``attribute_linear`` can skip a separate
    ``forward(ir)`` at target-selection time: they're the same numbers a
    re-run would produce.
    """

    def is_wanted(name: str) -> bool:
        if name in _GLOBAL_HOOK_NAMES:
            return True
        return any(suffix in name for suffix in _PER_LAYER_HOOK_SUFFIXES)

    with torch.no_grad():
        logits, cache = transformer.run_with_cache(
            tokens.unsqueeze(0),
            names_filter=is_wanted,
            return_cache_object=False,
        )
    # `run_with_cache` is typed `Output | tuple[Output, Tensor]` in TL; at
    # runtime with logits-default-loss_fn it's always a Tensor here.
    assert isinstance(logits, torch.Tensor)
    return logits, cache


# --- Per-layer extraction ---------------------------------------------------


def _linearize_layer(
    transformer: HookedTransformer,
    transcoder: Transcoder,
    layer_idx: int,
    cache: dict[str, torch.Tensor],
    dtype: torch.dtype,
    zero_positions: slice,
    min_activation_threshold: float,
    is_causal_attention: bool,
) -> LinearizedLayer:
    block = transformer.blocks[layer_idx]
    attention = _linearize_attention(
        transformer, block, layer_idx, cache, dtype, is_causal_attention
    )
    mlp = _linearize_mlp(
        transformer,
        block,
        transcoder,
        layer_idx,
        cache,
        dtype,
        zero_positions,
        min_activation_threshold,
    )
    return LinearizedLayer(layer_idx=layer_idx, attention=attention, mlp=mlp)


def _linearize_attention(
    transformer: HookedTransformer,
    block: Any,
    layer_idx: int,
    cache: dict[str, torch.Tensor],
    dtype: torch.dtype,
    is_causal_attention: bool,
) -> LinearizedAttention:
    pattern = cache[f"blocks.{layer_idx}.attn.hook_pattern"].squeeze(0).detach().to(dtype)
    pre_norm = _snapshot_norm(
        ln=block.ln1,
        scale=cache[f"blocks.{layer_idx}.ln1.hook_scale"],
        input_acts=cache[f"blocks.{layer_idx}.hook_resid_pre"],
        is_rmsnorm=_is_rmsnorm(transformer),
        dtype=dtype,
    )
    # GQA models: TL's ``W_V`` property hands out the KV weights expanded to
    # query heads (``repeat_interleave``); dedupe back to per-KV-head storage
    # so the V projections do 1/n_kv_groups of the work. Exact, not an
    # approximation: verified row-for-row before deduping.
    W_V, b_V, n_kv_groups = _dedupe_kv_heads(
        block.attn.W_V.detach().to(dtype),
        _optional(block.attn, "b_V", dtype),
        getattr(transformer.cfg, "n_key_value_heads", None),
    )
    return LinearizedAttention(
        pattern=pattern,
        W_V=W_V,
        W_O=block.attn.W_O.detach().to(dtype),
        b_V=b_V,
        b_O=_optional(block.attn, "b_O", dtype),
        pre_norm=pre_norm,
        is_causal=is_causal_attention,
        # One transpose-copy here instead of one per backward call: the
        # primitives' V-side projections run as single GEMMs against this.
        W_V_flat=W_V.permute(0, 2, 1).reshape(-1, W_V.shape[1]).contiguous(),
        n_kv_groups=n_kv_groups,
    )


def _dedupe_kv_heads(
    W_V: torch.Tensor, b_V: torch.Tensor | None, n_kv_heads: Any
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """Collapse query-head-expanded V weights back to per-KV-head storage.

    Returns ``(W_V, b_V, n_kv_groups)``. For MHA (or any configuration we
    can't verify) this is the identity with ``n_kv_groups=1``.

    The check is self-validating rather than trusting TL internals: the
    expanded tensor is viewed as ``[n_kv_heads, groups, ...]`` and deduped
    only if every group's rows are bit-identical copies of the first: i.e.
    the tensor really is ``repeat_interleave(kv_weights, groups, dim=0)``.
    Any other layout (exotic architectures, future TL changes) falls back to
    the exact expanded path. One comparison pass per layer at linearize time.
    """
    n_heads = W_V.shape[0]
    if (
        not isinstance(n_kv_heads, int)
        or n_kv_heads <= 0
        or n_kv_heads >= n_heads
        or n_heads % n_kv_heads != 0
    ):
        return W_V, b_V, 1
    groups = n_heads // n_kv_heads

    W_grouped = W_V.view(n_kv_heads, groups, *W_V.shape[1:])
    if not torch.equal(W_grouped, W_grouped[:, :1].expand_as(W_grouped)):
        return W_V, b_V, 1

    b_V_kv = None
    if b_V is not None:
        b_grouped = b_V.view(n_kv_heads, groups, b_V.shape[-1])
        if not torch.equal(b_grouped, b_grouped[:, :1].expand_as(b_grouped)):
            return W_V, b_V, 1
        b_V_kv = b_grouped[:, 0].contiguous()

    return W_grouped[:, 0].contiguous(), b_V_kv, groups


def _linearize_mlp(
    transformer: HookedTransformer,
    block: Any,
    transcoder: Transcoder,
    layer_idx: int,
    cache: dict[str, torch.Tensor],
    dtype: torch.dtype,
    zero_positions: slice,
    min_activation_threshold: float,
) -> LinearizedMLP:
    pre_norm = _snapshot_norm(
        ln=block.ln2,
        scale=cache[f"blocks.{layer_idx}.ln2.hook_scale"],
        input_acts=cache[f"blocks.{layer_idx}.hook_resid_mid"],
        is_rmsnorm=_is_rmsnorm(transformer),
        dtype=dtype,
    )

    mlp_in = cache[f"blocks.{layer_idx}.mlp.hook_in"].squeeze(0)
    mlp_out = cache[f"blocks.{layer_idx}.mlp.hook_out"].squeeze(0)

    # Filter at the source: features that the encoder sees zero'd at
    # ``zero_positions`` never become active, and features that fire below
    # ``min_activation_threshold`` are dropped before the lazy decoder fetch
    # so we don't need to construct and discard a second IR after the fact.
    active, reconstruction = _extract_active_features(
        transcoder, mlp_in, zero_positions, min_activation_threshold
    )
    error_vec = (mlp_out - reconstruction).detach().clone().to(dtype)
    if zero_positions != _EMPTY_SLICE:
        error_vec[zero_positions] = 0

    # Sort active features by position so backward can consume each
    # position-group as a contiguous view of ``W_dec_active`` (zero
    # allocation, one fewer dispatch per group per call).
    sort_idx = torch.argsort(active["positions"], stable=True)
    positions = active["positions"][sort_idx]
    feature_idx = active["feature_idx"][sort_idx]
    activations = active["activations"][sort_idx]
    b_enc_rows = active["b_enc_rows"][sort_idx]
    W_enc_rows = active["W_enc_rows"][sort_idx]
    W_dec_rows = active["W_dec_rows"][sort_idx]

    position_groups = _build_position_groups(positions)
    group_positions, group_starts, group_lengths = _position_group_tensors(
        position_groups, device=positions.device
    )

    return LinearizedMLP(
        active_positions=positions,
        active_feature_idx=feature_idx,
        active_activations=activations.to(dtype),
        W_enc_active=W_enc_rows.to(dtype),
        W_dec_active=W_dec_rows.to(dtype),
        b_enc_active=b_enc_rows.to(dtype),
        b_dec=transcoder.b_dec.detach().to(dtype),
        d_transcoder=int(transcoder.b_enc.shape[0]),
        pre_norm=pre_norm,
        error_vec=error_vec,
        position_groups=position_groups,
        group_positions=group_positions,
        group_starts=group_starts,
        group_lengths=group_lengths,
    )


def _extract_active_features(
    transcoder: Transcoder,
    mlp_in: torch.Tensor,
    zero_positions: slice,
    min_activation_threshold: float,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Run the transcoder via its sparse-aware APIs.

    Mirrors ``circuit_tracer``'s ``TranscoderSet.compute_attribution_components``:
    one ``encode_sparse`` call materializes the encoder once per layer, then a
    sparse-row decoder read via ``_get_decoder_vectors`` hits the lazy
    safetensors path so only the bytes for active features are loaded.

    The naive access pattern (``transcoder.encode`` + ``post_acts @ W_dec`` +
    ``W_enc[idx]`` + ``W_dec[idx]``) triggers four full-matrix loads per layer
    under ``lazy_encoder=True / lazy_decoder=True``: what made the POC's
    earliest Qwen3-4B linearize stall for minutes on disk I/O.

    With ``min_activation_threshold > 0`` we drop sub-threshold features
    *between* ``encode_sparse`` and ``_get_decoder_vectors`` so the decoder
    fetch reads only the rows we keep. Their reconstruction contribution
    flows into ``error_vec`` automatically (the caller computes ``mlp_out -
    reconstruction``), preserving the decomposition.
    """
    with torch.no_grad():
        sparse_acts, active_encoders = transcoder.encode_sparse(
            mlp_in, zero_positions=zero_positions
        )
        pos_idx, feat_idx = sparse_acts.indices()
        values = sparse_acts.values()

        if min_activation_threshold > 0.0:
            keep = values >= min_activation_threshold
            pos_idx = pos_idx[keep]
            feat_idx = feat_idx[keep]
            values = values[keep]
            active_encoders = active_encoders[keep]

        W_dec_rows = transcoder._get_decoder_vectors(feat_idx.cpu())

        # Reconstruction = sum_f a_f * W_dec[f] + b_dec, scattered to active
        # positions. Built by hand instead of via decode_sparse() because
        # decode_sparse returns *scaled* decoder rows; we want raw W_dec rows
        # separately for the IR.
        scaled = W_dec_rows * values[:, None]
        reconstruction = torch.zeros_like(mlp_in)
        reconstruction.index_add_(0, pos_idx, scaled)
        reconstruction = reconstruction + transcoder.b_dec
        # ``W_skip``/``compute_skip`` are optional on the transcoder: not part
        # of the Protocol since most transcoders don't have them. Access via
        # getattr so type checking stays clean.
        compute_skip = getattr(transcoder, "compute_skip", None)
        if getattr(transcoder, "W_skip", None) is not None and compute_skip is not None:
            reconstruction = reconstruction + compute_skip(mlp_in)

    device, dtype = mlp_in.device, mlp_in.dtype

    if values.numel() == 0:
        return _empty_active(transcoder.d_model, device, dtype), reconstruction.detach()

    return {
        "positions": pos_idx,
        "feature_idx": feat_idx,
        "activations": values.detach(),
        "W_enc_rows": active_encoders.detach(),
        "W_dec_rows": W_dec_rows.detach(),
        "b_enc_rows": transcoder.b_enc[feat_idx].detach(),
    }, reconstruction.detach()


def _empty_active(
    d_model: int, device: torch.device, dtype: torch.dtype
) -> dict[str, torch.Tensor]:
    empty_long = torch.empty(0, dtype=torch.long, device=device)
    empty_val = torch.empty(0, dtype=dtype, device=device)
    empty_rows = torch.empty(0, d_model, dtype=dtype, device=device)
    return {
        "positions": empty_long,
        "feature_idx": empty_long.clone(),
        "activations": empty_val,
        "W_enc_rows": empty_rows,
        "W_dec_rows": empty_rows.clone(),
        "b_enc_rows": empty_val.clone(),
    }


def _build_position_groups(positions_sorted: torch.Tensor) -> tuple[tuple[int, int, int], ...]:
    """Group sorted positions into ``(position, start, length)`` runs.

    Requires ``positions_sorted`` to be ascending. One CPU sync via
    ``unique_consecutive(...).tolist()`` per layer at linearize time: a
    one-time cost; no per-batch hits in the backward hot loop.
    """
    if positions_sorted.numel() == 0:
        return ()
    unique_pos, counts = torch.unique_consecutive(positions_sorted, return_counts=True)
    starts = torch.zeros_like(counts)
    starts[1:] = counts[:-1].cumsum(0)
    return tuple(
        (int(p), int(s), int(c))
        for p, s, c in zip(
            unique_pos.cpu().tolist(),
            starts.cpu().tolist(),
            counts.cpu().tolist(),
            strict=True,
        )
    )


def _position_group_tensors(
    position_groups: tuple[tuple[int, int, int], ...], *, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tensorize ``position_groups`` once at linearize time for CUDA fast paths."""
    if not position_groups:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty.clone(), empty.clone()

    positions, starts, lengths = zip(*position_groups, strict=True)
    return (
        torch.tensor(positions, dtype=torch.long, device=device),
        torch.tensor(starts, dtype=torch.long, device=device),
        torch.tensor(lengths, dtype=torch.long, device=device),
    )


def _is_causal_transformer(transformer: HookedTransformer) -> bool:
    """Return whether the transformer uses causal attention.

    Read from the TL config instead of scanning the captured pattern: a
    pattern-based check would launch one ``triu`` + reduction + sync per
    layer, scaling quadratically with prompt length on exactly the long-
    prompt workloads where prefix-mode is supposed to be a win.
    """
    return getattr(transformer.cfg, "attention_dir", "causal") == "causal"


# --- Norm + small helpers ---------------------------------------------------


def _snapshot_norm(
    *,
    ln: Any,
    scale: torch.Tensor,
    input_acts: torch.Tensor,
    is_rmsnorm: bool,
    dtype: torch.dtype,
) -> NormSnapshot:
    """Capture one Norm op's prompt-specific scale + learned params.

    TL's ``hook_scale`` returns shape ``[batch, n_pos, 1]`` or
    ``[batch, n_pos]``; we drop both the batch and trailing singleton.
    """
    scale_t = scale.squeeze(0)
    if scale_t.ndim > 1 and scale_t.shape[-1] == 1:
        scale_t = scale_t.squeeze(-1)
    input_t = input_acts.squeeze(0)
    return NormSnapshot(
        scale=scale_t.detach().to(dtype),
        gamma=ln.w.detach().to(dtype),
        mean=None if is_rmsnorm else input_t.mean(dim=-1).detach().to(dtype),
        beta=None if is_rmsnorm else _optional(ln, "b", dtype),
    )


def _snapshot_final_norm(
    transformer: HookedTransformer, cache: dict[str, torch.Tensor], dtype: torch.dtype
) -> NormSnapshot:
    last_layer = transformer.cfg.n_layers - 1
    return _snapshot_norm(
        ln=transformer.ln_final,
        scale=cache["ln_final.hook_scale"],
        input_acts=cache[f"blocks.{last_layer}.hook_resid_post"],
        is_rmsnorm=_is_rmsnorm(transformer),
        dtype=dtype,
    )


def _is_rmsnorm(transformer: HookedTransformer) -> bool:
    return str(transformer.cfg.normalization_type).startswith("RMS")


def _optional(module: Any, attr: str, dtype: torch.dtype) -> torch.Tensor | None:
    """Detached ``module.<attr>`` cast to ``dtype``, or ``None`` if absent."""
    tensor = getattr(module, attr, None)
    if not isinstance(tensor, torch.Tensor):
        return None
    return tensor.detach().to(dtype)
