"""Pure-function primitives over the linearized IR.

Forward (``apply_norm``, ``apply_attention``, ``apply_mlp``, ``forward``) and
backward (``backward_norm``, ``backward_attention``, ``backward_inject_batch``)
are pure functions: tensors in, tensors out. No model lookups, no autograd
graph, no global state. Composable.

Forward and backward live in the same module on purpose: each backward is
the adjoint of the corresponding forward, and reading them side by side makes
the transpose relationship visible. ``test_adjoint.py`` verifies the relation
holds numerically.

The MLP path has no backward by design: gradient does not propagate through
the MLP substitution (mirrors upstream's ``(acts - skip).detach()``
convention). Only attention paths and the residual stream propagate.

Backend dispatch: the two ops that have accelerated implementations
(``pattern_apply`` for the causal pattern reduction, ``feature_dot_apply``
for the per-feature decoder dot) are exposed as module-level function
pointers. They default to the reference (pure-PyTorch) implementations
below. ``latref.set_backend("triton")`` swaps them for triton-backed wrappers
that fall back to ref per-call when the kernel can't apply. This keeps
``primitives.py`` accelerator-agnostic: no ``import triton``, no
``if backend ==`` branching: while letting users opt into hardware
kernels with a single line of code.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from latref.ir import (
    LinearizedAttention,
    LinearizedAttribution,
    LinearizedMLP,
    NormSnapshot,
)

# --- Forward primitives -----------------------------------------------------


def apply_norm(snapshot: NormSnapshot, x: torch.Tensor) -> torch.Tensor:
    """Apply a Norm operation: frozen scale, dynamic mean.

    Forward semantics match upstream's frozen-scale LN: ``scale`` is taken
    from the snapshot (this is what linearizes the model), but ``mean`` is
    recomputed dynamically from ``x``. The dynamic mean preserves linearity
    of the operator while keeping the backward adjoint consistent with
    upstream's attribution (which lets gradient flow through mean-centering).

    For LayerNorm: ``out = (x - x.mean(-1)) / scale * gamma + beta``.
    For RMSNorm:   ``out = x / scale * gamma``.

    Args:
        snapshot: per-position frozen ``scale`` plus learned ``gamma`` and
            (LayerNorm only) ``beta``. ``snapshot.mean`` is *not* used here;
            it's retained in the IR for verification (it equals
            ``x.mean(-1)`` on the snapshot input by construction).
        x: input activations, shape ``[..., n_pos, d_model]``.

    Returns:
        Normalized output, same shape as ``x``.
    """
    n_pos = x.shape[-2]
    scale = snapshot.scale[:n_pos]

    if snapshot.mean is not None:
        x = x - x.mean(dim=-1, keepdim=True)
    x = x / scale.unsqueeze(-1)
    x = x * snapshot.gamma
    if snapshot.beta is not None:
        x = x + snapshot.beta
    return x


def apply_attention(attn: LinearizedAttention, resid_in: torch.Tensor) -> torch.Tensor:
    """Linearized attention path: pre-norm + V projection + frozen pattern + O projection.

    The attention pattern is frozen at snapshot time, so this is a
    deterministic linear operator on ``resid_in``. Q and K are unused (they
    only compute the pattern, which is a constant here).

    Args:
        attn: snapshotted attention path for one layer.
        resid_in: residual stream entering the block, ``[n_pos, d_model]`` or
            ``[B, n_pos, d_model]``.

    Returns:
        Attention contribution to the residual stream (the delta to add back),
        same leading shape as ``resid_in``.
    """
    normed = apply_norm(attn.pre_norm, resid_in)

    # Einsum indices: p/q=positions, k=key_pos, d=d_model, h=n_heads, e=d_head.
    # Leading "..." supports unbatched and batched inputs without separate paths.
    # The V projection prefers the precomputed flat layout: one GEMM with no
    # per-call transpose copy (see ``LinearizedAttention.W_V_flat``). It runs
    # per KV head; for GQA the result is expanded to query heads only after
    # the projection (and bias), so the GEMM does 1/n_kv_groups of the work.
    n_heads, d_head, d_model = attn.W_O.shape
    if attn.W_V_flat is not None:
        v = (normed @ attn.W_V_flat.T).view(*normed.shape[:-1], -1, d_head)
    else:
        v = torch.einsum("...pd, hde -> ...phe", normed, attn.W_V)
    if attn.b_V is not None:
        v = v + attn.b_V
    if attn.n_kv_groups > 1:
        v = v.repeat_interleave(attn.n_kv_groups, dim=-2)

    z = torch.einsum("hqk, ...khe -> ...qhe", attn.pattern, v)

    # W_O's head-major layout reshapes to a GEMM operand as a free view.
    out = z.reshape(*z.shape[:-2], n_heads * d_head) @ attn.W_O.reshape(n_heads * d_head, d_model)
    if attn.b_O is not None:
        out = out + attn.b_O

    return out


def apply_mlp(mlp: LinearizedMLP, resid_in: torch.Tensor) -> torch.Tensor:
    """Linearized MLP path: pre-norm + sparse transcoder + error residual.

    Frozen-active-feature approximation: features that fired on the snapshot
    are treated as if their activation function were the identity for them;
    activations are *recomputed* from the input via ``W_enc_active`` (not
    looked up from the snapshot). Features that didn't fire are ignored. The
    error vector absorbs whatever the transcoder couldn't reconstruct.

    On the snapshot prompt this reproduces the model's MLP exactly. For small
    input perturbations it gives the linear response around that operating
    point; for large perturbations the frozen-active-set approximation
    breaks down.

    Args:
        mlp: snapshotted MLP path for one layer.
        resid_in: residual stream entering the MLP (post-attn, pre-LN2),
            ``[n_pos, d_model]``.

    Returns:
        MLP contribution to the residual stream, ``[n_pos, d_model]``.
    """
    normed = apply_norm(mlp.pre_norm, resid_in)

    reconstruction = torch.zeros_like(resid_in)
    if mlp.n_active > 0:
        # Per-feature pre-activation: dot(W_enc[f], normed[pos[f]]) + b_enc[f].
        # Gather then row-dot is faster than a full GEMM through inactive features.
        normed_at_active = normed.index_select(0, mlp.active_positions)
        activations = (normed_at_active * mlp.W_enc_active).sum(dim=-1) + mlp.b_enc_active

        # Scatter activation * W_dec rows back to their positions.
        scaled_decoders = activations.unsqueeze(-1) * mlp.W_dec_active
        reconstruction.index_add_(0, mlp.active_positions, scaled_decoders)

    reconstruction = reconstruction + mlp.b_dec
    return reconstruction + mlp.error_vec


def forward(ir: LinearizedAttribution) -> torch.Tensor:
    """Run the linearized model end-to-end. Returns logits at every position.

    Pure composition of per-block primitives plus the final norm and unembed.
    On the snapshot prompt the result equals ``model.forward(prompt)`` within
    floating-point tolerance.

    Returns:
        Logits, shape ``[n_pos, d_vocab]``.
    """
    resid = ir.resid_0
    for layer in ir.layers:
        resid = resid + apply_attention(layer.attention, resid)
        resid = resid + apply_mlp(layer.mlp, resid)

    final = apply_norm(ir.final_norm, resid)
    logits = final @ ir.W_unembed
    if ir.b_unembed is not None:
        logits = logits + ir.b_unembed
    return logits


# --- Backward primitives ----------------------------------------------------


def backward_norm(snapshot: NormSnapshot, d_out: torch.Tensor) -> torch.Tensor:
    """Backward of ``apply_norm``'s linear part (frozen scale, dynamic mean).

    Forward linear part ``L(x)``:
      LayerNorm: ``L(x) = (x - mean(x)) / scale * gamma``
      RMSNorm:   ``L(x) = x / scale * gamma``

    Adjoint ``L^T(d_out)``:
      LayerNorm: ``L^T(d_out) = c - mean(c)``  where  ``c = d_out * gamma / scale``
      RMSNorm:   ``L^T(d_out) = c``

    The "subtract mean of c" step is the adjoint of "x - mean(x)". RMSNorm
    has no mean-centering step, hence none in its adjoint either.

    Args:
        snapshot: same ``NormSnapshot`` used at forward time.
        d_out: gradient at the norm's output, ``[..., n_pos, d_model]``.

    Returns:
        Gradient at the norm's input, same shape as ``d_out``.
    """
    n_pos = d_out.shape[-2]
    scale = snapshot.scale[:n_pos]

    d_normed = d_out * snapshot.gamma
    d_centered = d_normed / scale.unsqueeze(-1)
    if snapshot.mean is not None:
        return d_centered - d_centered.mean(dim=-1, keepdim=True)
    return d_centered


def backward_attention(attn: LinearizedAttention, d_out: torch.Tensor) -> torch.Tensor:
    """Backward of ``apply_attention``'s linear part (frozen pattern, biases stripped).

    Each forward step is a linear op; its backward is the transpose. Forward
    and backward read in opposite order::

        out = z W_O              ->  d_z = d_out W_O^T
        z   = pattern v          ->  d_v = pattern^T d_z
        v   = normed W_V         ->  d_normed = d_v W_V^T
        normed = apply_norm(...) ->  d_resid_in = backward_norm(...)

    Args:
        attn: same ``LinearizedAttention`` used at forward time.
        d_out: gradient at the attention output, ``[n_pos, d_model]`` or
            ``[B, n_pos, d_model]``.

    Returns:
        Gradient at the attention input (pre-norm), same shape as ``d_out``.
    """
    n_pos = d_out.shape[-2]
    if n_pos < attn.pattern.shape[-1] and not attn.is_causal:
        raise ValueError("prefix backward_attention requires causal attention")

    pattern = attn.pattern[:, :n_pos, :n_pos]

    # Steps 1 and 3 are the dominant FLOPs of the whole backward sweep. Run
    # them as single GEMMs: W_O reshapes to a [n_heads*d_head, d_model]
    # operand for free (head-major layout), and W_V_flat is the precomputed
    # equivalent for the V side: the einsum forms cost a transpose copy of
    # the weight per call. Einsum fallback covers IRs without the flat.
    n_heads, d_head, d_model = attn.W_O.shape
    W_O_flat = attn.W_O.reshape(n_heads * d_head, d_model)
    d_z = (d_out @ W_O_flat.T).view(*d_out.shape[:-1], n_heads, d_head)
    d_v = pattern_apply(pattern, d_z, is_causal=attn.is_causal)
    if attn.n_kv_groups > 1:
        # Adjoint of the forward's repeat_interleave expansion: query heads
        # sharing a KV head sum into it, and the V GEMM below then runs at
        # KV-head width: 1/n_kv_groups of the expanded-weight FLOPs.
        d_v = d_v.view(*d_v.shape[:-2], n_heads // attn.n_kv_groups, attn.n_kv_groups, d_head).sum(
            dim=-2
        )
    if attn.W_V_flat is not None:
        d_normed = d_v.reshape(*d_v.shape[:-2], -1) @ attn.W_V_flat
    else:
        d_normed = torch.einsum("...phe, hde -> ...pd", d_v, attn.W_V)
    return backward_norm(attn.pre_norm, d_normed)


def _pattern_apply_ref(
    pattern: torch.Tensor, d_z: torch.Tensor, *, is_causal: bool
) -> torch.Tensor:
    """Reference implementation of the ``pattern.T @ d_z`` step in ``backward_attention``.

    Computes ``d_v[..., k, h, e] = sum_q pattern[h, q, k] * d_z[..., q, h, e]``
    as a dense einsum. When pattern is causal (upper triangle zero), the
    ``q < k`` terms contribute nothing: the triton-backed swap in
    ``latref._triton`` uses that fact to iterate only the lower triangle. The
    ``is_causal`` flag is accepted here so the signature matches the swap
    exactly; the dense einsum doesn't need it.
    """
    return torch.einsum("hqk, ...qhe -> ...khe", pattern, d_z)


# --- Batched attribution sweep ----------------------------------------------


@dataclass(frozen=True)
class BatchedAttributionRow:
    """A batch of attribution rows returned by ``backward_inject_batch``.

    Each row's contribution is the *direct effect* of a source node on the
    corresponding injection target: how much the target would change if the
    source's value were set to zero (computed exactly under the linearized
    model).

    Layout: leading dim B is the batch:

      - ``features``: ``[B, total_active_features]``; one entry per active
        transcoder feature across all layers. Order matches the layer-by-layer
        walk of ``ir.layers[l].mlp.active_*``.
      - ``errors``:   ``[B, n_layers, n_pos]``; one entry per
        ``(layer, position)`` error node.
      - ``tokens``:   ``[B, n_pos]``; one entry per input token embedding.
    """

    features: torch.Tensor
    errors: torch.Tensor
    tokens: torch.Tensor


def backward_inject_batch(
    ir: LinearizedAttribution,
    *,
    inject_layers: torch.Tensor,
    inject_positions: torch.Tensor,
    inject_vectors: torch.Tensor,
    inject_layer_list: Sequence[int] | None = None,
    max_inject_position: int | None = None,
) -> BatchedAttributionRow:
    """Compute attribution rows for ``B`` injections in one backward sweep.

    Each batch element can target a different ``(layer, position)``. Logit
    injections (``inject_layer == n_layers``) and feature injections
    (``inject_layer < n_layers``) can be mixed freely in the same batch.

    Args:
        ir: linearized IR to attribute over.
        inject_layers: ``[B]`` long tensor. Values in ``[0, n_layers]``.
            ``n_layers`` means "post-final-norm" (logit attribution); a value
            ``l < n_layers`` means "post-LN2 of layer ``l``" (feature
            attribution at that layer's transcoder input).
        inject_positions: ``[B]`` long tensor of token positions.
        inject_vectors: ``[B, d_model]`` injection directions. For feature
            attribution this is ``W_enc[feature]``; for logit attribution it
            is ``W_unembed[:, token]``.
        inject_layer_list: the distinct values of ``inject_layers`` as Python
            ints, when the caller already has them host-side. Without it this
            function derives the set from ``inject_layers``: a GPU->CPU sync
            per call that stalls kernel dispatch. The phase runners track
            layer metadata on CPU precisely so they can pass this.
        max_inject_position: ``int(inject_positions.max())``, when the caller
            already has it host-side. Same sync-avoidance story as
            ``inject_layer_list``.

    Returns:
        ``BatchedAttributionRow`` with leading batch dim B.
    """
    if inject_layers.shape != inject_positions.shape:
        raise ValueError(
            f"inject_layers and inject_positions must have the same shape; "
            f"got {tuple(inject_layers.shape)} vs {tuple(inject_positions.shape)}"
        )
    if inject_layers.ndim != 1:
        raise ValueError(f"inject_layers must be 1-D; got shape {tuple(inject_layers.shape)}")
    if inject_vectors.shape != (inject_layers.shape[0], ir.d_model):
        raise ValueError(
            f"inject_vectors shape {tuple(inject_vectors.shape)} "
            f"!= ({inject_layers.shape[0]}, {ir.d_model})"
        )

    batch_size = inject_layers.shape[0]
    n_pos = ir.n_pos
    d_model = ir.d_model
    device = ir.resid_0.device
    dtype = inject_vectors.dtype
    prefix_len = _causal_prefix_len(ir, inject_positions, max_inject_position)

    feature_contribs = torch.zeros(batch_size, ir.total_active_features, dtype=dtype, device=device)
    error_contribs = torch.zeros(batch_size, ir.n_layers, n_pos, dtype=dtype, device=device)
    grad = torch.zeros(batch_size, prefix_len, d_model, dtype=dtype, device=device)

    # The set of distinct injection layers as Python ints. ``max_inject``
    # falls out of the sorted list (the adaptive-depth optimization); the set
    # lets the per-layer loop below test membership without any per-layer
    # device work. When the caller didn't pass ``inject_layer_list``, deriving
    # it here costs one GPU->CPU sync: the phase runners always pass it so
    # their hot loops dispatch sync-free.
    if inject_layer_list is None:
        unique_inject_layers = inject_layers.unique().cpu().tolist()
    else:
        unique_inject_layers = sorted({int(layer) for layer in inject_layer_list})
    max_inject = unique_inject_layers[-1]
    inject_layer_set = set(unique_inject_layers)
    start_layer = min(max_inject, ir.n_layers - 1)

    # Seed the gradient buffer with logit-layer injections (gradient enters
    # at the final norm). An injection seed is nonzero at exactly one
    # position per selected batch element, so the norm backward runs on the
    # selected ``[k, d_model]`` vectors and scatter-adds into ``grad``:
    # no grad-sized seed tensor, no full-tensor norm backward.
    grad_is_nonzero = False
    if max_inject == ir.n_layers:
        _add_inject_rows(
            grad,
            ir.final_norm,
            mask=inject_layers == ir.n_layers,
            positions=inject_positions,
            vectors=inject_vectors,
        )
        grad_is_nonzero = True

    # Walk layers from start_layer down to 0. ``feature_offset`` is the
    # column index in ``feature_contribs`` where this layer's features
    # begin; the prefix sum over MLP.n_active across all layers strictly
    # below ``start_layer + 1`` skips the slots reserved for layers we
    # don't visit on this sweep.
    feature_offset = sum(layer.mlp.n_active for layer in ir.layers[: start_layer + 1])
    for layer_idx in range(start_layer, -1, -1):
        layer = ir.layers[layer_idx]
        feature_offset -= layer.mlp.n_active

        if grad_is_nonzero:
            # If grad above is zero, _record_* produces zero. Skip it; the
            # already-zero contribs slots stay untouched. Runs before the
            # injection splice below: a feature's own seed must not feed its
            # layer's MLP records.
            _record_mlp_contributions_batched(
                mlp=layer.mlp,
                grad_at_mlp_out=grad,
                feature_contribs=feature_contribs,
                error_contribs_layer=error_contribs[:, layer_idx, :],
                feature_offset=feature_offset,
            )

        # Splice in feature injections that target this layer BEFORE the
        # attention backward: their gradient enters at ``resid_mid`` of this
        # layer (post-LN2): the same point the upstream gradient has
        # reached (the MLP path carries no gradient), so by linearity one
        # backward_attention call propagates both. Splicing after, as a
        # separate ``backward_attention(grad_mid)``, would double the
        # dominant matmuls at every injection layer. Membership test uses
        # the CPU-side ``inject_layer_set`` from function entry: no
        # per-layer sync.
        if layer_idx in inject_layer_set:
            _add_inject_rows(
                grad,
                layer.mlp.pre_norm,
                mask=inject_layers == layer_idx,
                positions=inject_positions,
                vectors=inject_vectors,
            )
            grad_is_nonzero = True

        if grad_is_nonzero:
            grad = grad + backward_attention(layer.attention, grad)

    # Token contributions from the gradient at resid_0.
    token_contribs = torch.zeros(batch_size, n_pos, dtype=dtype, device=device)
    token_contribs[:, :prefix_len] = (grad * ir.embed_vecs[:prefix_len]).sum(dim=-1)

    return BatchedAttributionRow(
        features=feature_contribs, errors=error_contribs, tokens=token_contribs
    )


# --- Private helpers for backward_inject_batch ------------------------------


def _causal_prefix_len(
    ir: LinearizedAttribution,
    inject_positions: torch.Tensor,
    max_inject_position: int | None,
) -> int:
    """Return the token prefix needed for this injection batch.

    Decoder-only causal attention guarantees that an injection at token
    position ``p`` can only have ancestors at positions ``<= p``. When every
    layer in the IR is marked causal, the backward sweep can therefore run on
    ``max(inject_positions) + 1`` positions and leave later-position outputs
    zero. Non-causal IRs fall back to the full prompt length.

    ``max_inject_position`` is the host-side ``int(inject_positions.max())``
    when the caller already has it; ``None`` derives it here at the cost of a
    GPU->CPU sync.
    """
    if not all(layer.attention.is_causal for layer in ir.layers):
        return ir.n_pos
    if max_inject_position is None:
        max_inject_position = int(inject_positions.max().item())
    return max_inject_position + 1


def _add_inject_rows(
    grad: torch.Tensor,
    snapshot: NormSnapshot,
    *,
    mask: torch.Tensor,
    positions: torch.Tensor,
    vectors: torch.Tensor,
) -> None:
    """Scatter-add the norm backward of per-row injection seeds into ``grad``.

    The injection seed for batch element ``b`` is ``vectors[b]`` at position
    ``positions[b]`` and zero elsewhere. ``backward_norm`` is per-position,
    so instead of materializing the seed as a grad-sized zero tensor and
    norm-backwarding all of it (two ``[B, prefix, d_model]`` temporaries plus
    a grad-sized add per splice), run it on the selected ``[k, d_model]``
    vectors and land the result with one indexed add. Op order matches
    ``backward_norm`` exactly (gamma multiply, then scale divide, then mean
    centering), so each written row is bit-identical to the dense path.

    Mutates ``grad`` in place; callers own the buffer.
    """
    batch_idx = mask.nonzero(as_tuple=False).squeeze(-1)
    pos = positions[batch_idx]
    c = vectors[batch_idx].to(grad.dtype) * snapshot.gamma
    c = c / snapshot.scale[pos].unsqueeze(-1)
    if snapshot.mean is not None:
        c = c - c.mean(dim=-1, keepdim=True)
    # ``(batch, position)`` pairs are unique within a splice (one injection
    # per batch element), but accumulate=True keeps the add well-defined
    # regardless and composes with prior splices into the same buffer.
    grad.index_put_((batch_idx, pos), c, accumulate=True)


def _record_mlp_contributions_batched(
    *,
    mlp: LinearizedMLP,
    grad_at_mlp_out: torch.Tensor,
    feature_contribs: torch.Tensor,
    error_contribs_layer: torch.Tensor,
    feature_offset: int,
) -> None:
    """Record feature + error contributions at one layer's MLP output.

    Uses ``LinearizedMLP.position_groups``: precomputed at linearize time:
    so the position-grouped GEMM loop runs without per-call CUDA syncs from
    ``unique().tolist()`` / ``nonzero()``. Two wins over a naive broadcast:
    (1) no ``[B, n_active, d_model]`` intermediate (multi-GB at Qwen3-4B
    scale); (2) sync-free, alloc-free hot loop.

    For each active feature ``f`` at layer ``l``, position ``p_f``::

        contrib[f] = a_f * (grad_at_mlp_out[p_f] * W_dec[f])

    For each ``(layer, position)`` error node::

        error_contrib[p] = grad_at_mlp_out[p] * error_vec[p]
    """
    if mlp.n_active > 0:
        # Causal-prefix slicing: features whose token position is >=
        # prefix_len have provably-zero gradient and don't need to be
        # materialized. ``active_end`` is the count of features in
        # ``[0, prefix_len)`` (features are position-sorted ascending, so
        # ``active_end`` is the ``start`` of the first group with pos >=
        # prefix_len, or ``mlp.n_active`` if all groups are in-prefix).
        # Skipping the trailing features avoids alloc + mul + slice-copy
        # of (n_active - active_end) zeros per layer per call: at small
        # prefix_len on Qwen3-4B that's most of the layer's features.
        prefix_len = grad_at_mlp_out.shape[1]
        active_end = _active_feature_prefix_len(mlp, prefix_len)
        if active_end > 0:
            dot_with_W_dec = feature_dot_apply(grad_at_mlp_out, mlp, active_end=active_end)
            per_feature = mlp.active_activations[:active_end] * dot_with_W_dec
            feature_contribs[:, feature_offset : feature_offset + active_end] = per_feature

    # Fused mul + reduce: ``(grad * error_vec).sum(-1)`` dispatches as
    # ``mul`` + ``sum`` + ``copy_`` (3 kernels); einsum collapses to 2.
    # Bit-identical to the broadcast form.
    prefix_len = grad_at_mlp_out.shape[1]
    error_contribs_layer[:, :prefix_len].copy_(
        torch.einsum("bpd,pd->bp", grad_at_mlp_out, mlp.error_vec[:prefix_len])
    )


def _active_feature_prefix_len(mlp: LinearizedMLP, prefix_len: int) -> int:
    """Return how many position-sorted active features fall inside ``prefix_len``.

    Features in ``mlp`` are sorted by position ascending, so the count of
    features with ``position < prefix_len`` equals the ``start`` of the
    first group at or beyond ``prefix_len``. Linear scan over
    ``position_groups`` (tens of entries typically: fast on CPU); could
    be bisect'd against a precomputed positions array if profiles say so.
    """
    for pos, start, _length in mlp.position_groups:
        if pos >= prefix_len:
            return start
    return mlp.n_active


def _feature_dot_apply_ref(
    grad: torch.Tensor, mlp: LinearizedMLP, *, active_end: int | None = None
) -> torch.Tensor:
    """Reference per-feature decoder dot: ``dot[b, f] = grad[b, positions[f], :] * W_dec[f, :]``.

    Per group: one GEMM + one contiguous-slice copy. The ``W_dec`` view comes
    from ``narrow(0, start, length)`` rather than ``index_select``: no
    allocation, one fewer dispatch per group per backward call (~216
    dispatches/call on Qwen3-4B with 36 layers * 6 positions). All ops async
    on GPU.

    ``active_end`` (when set) truncates the returned ``dot`` to the first
    ``active_end`` features. Used by the causal-prefix path to avoid
    allocating + writing zeros for features whose position is beyond the
    current backward batch's ``max_pos``. ``None`` returns the full
    ``[B, n_active]`` tensor.
    """
    if active_end is None:
        active_end = mlp.n_active

    batch_size = grad.shape[0]
    dot = torch.zeros(batch_size, active_end, dtype=grad.dtype, device=grad.device)
    W_dec = mlp.W_dec_active
    prefix_len = grad.shape[1]

    for pos, start, length in mlp.position_groups:
        if pos >= prefix_len or start >= active_end:
            break
        length = min(length, active_end - start)
        W_subset = W_dec.narrow(0, start, length)  # view, no allocation
        grad_at_pos = grad[:, pos, :]  # [B, d_model], also a view
        dot[:, start : start + length] = grad_at_pos @ W_subset.T  # [B, length]

    return dot


# --- Backend pointers -------------------------------------------------------
#
# Module-level rebindable callables. Default to the reference implementations
# above. ``latref.set_backend("triton")`` swaps them for triton-backed wrappers
# from ``latref._triton``; ``latref.set_backend("ref")`` restores these defaults.
# Call sites above (``backward_attention``, ``_record_mlp_contributions_batched``)
# go through these names so adding a new backend never touches this module.


pattern_apply = _pattern_apply_ref
feature_dot_apply = _feature_dot_apply_ref
