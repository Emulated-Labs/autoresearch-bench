"""Triton-accelerated kernels for the two hot ops in the backward sweep.

This module is only imported when the user explicitly opts in via
``latref.set_backend("triton")``. The default ``"ref"`` backend never imports
triton, so ``latref`` is fully usable without the optional ``triton`` dependency
installed.

What lives here:

- ``_pattern_apply_triton``: drop-in replacement for the einsum
  ``pattern.T @ d_z`` step in ``backward_attention``. Uses a triangular-tile
  kernel that iterates only the lower triangle of the causal pattern, saving
  ~half the FLOPs over the dense einsum.
- ``_feature_dot_apply_triton``: drop-in replacement for the per-position
  GEMM loop in ``_record_mlp_contributions_batched``. Uses a grouped-GEMM
  kernel that maps all live position groups into one launch.
- ``install(primitives)``: rebinds the ``pattern_apply`` / ``feature_dot_apply``
  function pointers in ``latref.primitives`` so subsequent calls go through the
  triton wrappers above.

Each wrapper does its own per-call applicability check (dtype, device,
causality, etc.) and falls back to the reference implementation in
``latref.primitives`` when the kernel can't run. So after ``set_backend("triton")``
it's always safe to call the primitives on any input: they just dispatch
to ref when the kernel can't apply.

Tile-size knobs ``LAT_FEATURE_DOT_BLOCK_B / _F / _D`` remain env-var
controlled: those are real tuning values worth A/B-ing across runs.
"""

import os
import weakref
from bisect import bisect_left
from typing import Any

import torch
import triton  # type: ignore[reportMissingImports]
import triton.language as tl  # type: ignore[reportMissingImports]

from latref.ir import LinearizedMLP
from latref.primitives import _feature_dot_apply_ref, _pattern_apply_ref

# --- Triangular pattern kernel ----------------------------------------------


_TRITON_TRIANGULAR_PATTERN_KERNEL: Any | None = None


def _pattern_apply_triton(
    pattern: torch.Tensor, d_z: torch.Tensor, *, is_causal: bool
) -> torch.Tensor:
    """Drop-in for ``einsum("hqk, ...qhe -> ...khe", pattern, d_z)``.

    Falls back to the reference einsum when the kernel can't apply
    (non-causal, non-CUDA, dtype mismatch). When the kernel does apply it
    only reads the lower triangle of ``pattern`` (q >= k), saving ~half the
    FLOPs vs the dense einsum.
    """
    if not _can_use_triangular_pattern(pattern, d_z, is_causal=is_causal):
        return _pattern_apply_ref(pattern, d_z, is_causal=is_causal)
    return _apply_pattern_triangular(pattern, d_z)


def _can_use_triangular_pattern(
    pattern: torch.Tensor, d_z: torch.Tensor, *, is_causal: bool
) -> bool:
    """True when the triangular-pattern kernel can be safely launched.

    Requires a causal pattern (the kernel masks ``k > q`` and only reads the
    lower triangle; feeding it a non-causal pattern would zero half the work
    and produce wrong results) plus matching CUDA tensors in a supported
    dtype.
    """
    if not is_causal:
        return False
    return (
        d_z.is_cuda
        and pattern.is_cuda
        and d_z.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and pattern.dtype == d_z.dtype
    )


def _apply_pattern_triangular(pattern: torch.Tensor, d_z: torch.Tensor) -> torch.Tensor:
    """Compute ``d_v[..., k, h, e] = sum_{q>=k} pattern[h, q, k] * d_z[..., q, h, e]``.

    Equivalent to ``einsum("hqk, ...qhe -> ...khe", pattern, d_z)`` when
    pattern is causal (upper triangle zero). The kernel iterates only the
    lower triangle (q >= k), saving ~half the FLOPs on this step.
    """
    kernel = _load_triton_triangular_pattern_kernel()

    unbatched = d_z.dim() == 3
    if unbatched:
        d_z = d_z.unsqueeze(0)

    batch_size, n_pos, n_heads, d_head = d_z.shape
    out = torch.empty_like(d_z)

    # Bigger tiles -> more compute per byte loaded -> less bandwidth-bound.
    # 64x64x64 with fp32 accumulator fits comfortably in A100/3090 SRAM, and
    # smaller tiles leave compute on the table. BLOCK_E matches d_head's
    # next-pow2 so one e-iteration covers the whole d_head dim (typical d_head
    # 64-128): a cap of 64 would chunk d_head=80 into [64, 16] and waste 75% of
    # the trailing tile's lanes to masking.
    BLOCK_K = 64
    BLOCK_Q = 64
    BLOCK_E = _next_pow2(d_head)

    grid = (batch_size * n_heads, triton.cdiv(n_pos, BLOCK_K))
    kernel[grid](
        pattern,
        d_z,
        out,
        n_pos,
        n_heads,
        d_head,
        pattern.stride(0),
        pattern.stride(1),
        pattern.stride(2),
        d_z.stride(0),
        d_z.stride(1),
        d_z.stride(2),
        d_z.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        BLOCK_K=BLOCK_K,
        BLOCK_Q=BLOCK_Q,
        BLOCK_E=BLOCK_E,
    )

    if unbatched:
        out = out.squeeze(0)
    return out


def _load_triton_triangular_pattern_kernel() -> Any:
    """Lazily JIT-compile the triangular pattern-apply kernel on first use."""
    global _TRITON_TRIANGULAR_PATTERN_KERNEL
    if _TRITON_TRIANGULAR_PATTERN_KERNEL is not None:
        return _TRITON_TRIANGULAR_PATTERN_KERNEL

    @triton.jit
    def _triangular_pattern_kernel(
        pattern_ptr,  # [n_heads, n_pos, n_pos]   lower triangular in (q, k)
        d_z_ptr,  # [B, n_pos, n_heads, d_head]
        out_ptr,  # [B, n_pos, n_heads, d_head]
        n_pos,
        n_heads,
        d_head,
        pattern_stride_h,
        pattern_stride_q,
        pattern_stride_k,
        d_z_stride_b,
        d_z_stride_q,
        d_z_stride_h,
        d_z_stride_e,
        out_stride_b,
        out_stride_k,
        out_stride_h,
        out_stride_e,
        BLOCK_K: tl.constexpr,  # type: ignore[reportInvalidTypeForm]
        BLOCK_Q: tl.constexpr,  # type: ignore[reportInvalidTypeForm]
        BLOCK_E: tl.constexpr,  # type: ignore[reportInvalidTypeForm]
    ):
        # Each program handles one (batch_id, head_id) and one k-block of
        # BLOCK_K output positions. The inner q loop starts at k_block_start
        # (smallest k in the block) because for any k in [k_block_start,
        # k_block_start + BLOCK_K), the lower-triangular pattern's nonzero
        # entries are at q >= k >= k_block_start.
        pid_bh = tl.program_id(0)
        pid_k = tl.program_id(1)

        batch_id = pid_bh // n_heads
        head_id = pid_bh % n_heads

        k_block_start = pid_k * BLOCK_K
        k_offsets = k_block_start + tl.arange(0, BLOCK_K)
        k_mask = k_offsets < n_pos

        for e_block_start in tl.range(0, d_head, BLOCK_E):  # type: ignore[reportGeneralTypeIssues]
            e_offsets = e_block_start + tl.arange(0, BLOCK_E)
            e_mask = e_offsets < d_head

            acc = tl.zeros((BLOCK_K, BLOCK_E), dtype=tl.float32)

            for q_block_start in tl.range(k_block_start, n_pos, BLOCK_Q):
                q_offsets = q_block_start + tl.arange(0, BLOCK_Q)
                q_mask = q_offsets < n_pos

                # Load pattern[head_id, q_block, k_block] with the causal
                # mask zeroing entries where k > q (within the block, the
                # smallest k's see all q's; the largest k's see only their
                # own column).
                pattern_ptrs = (
                    pattern_ptr
                    + head_id * pattern_stride_h
                    + q_offsets[:, None] * pattern_stride_q
                    + k_offsets[None, :] * pattern_stride_k
                )
                causal = k_offsets[None, :] <= q_offsets[:, None]
                pattern_mask = q_mask[:, None] & k_mask[None, :] & causal
                pattern_tile = tl.load(pattern_ptrs, mask=pattern_mask, other=0.0)

                # Load d_z[batch_id, q_block, head_id, e_block].
                d_z_ptrs = (
                    d_z_ptr
                    + batch_id * d_z_stride_b
                    + q_offsets[:, None] * d_z_stride_q
                    + head_id * d_z_stride_h
                    + e_offsets[None, :] * d_z_stride_e
                )
                d_z_tile = tl.load(
                    d_z_ptrs,
                    mask=q_mask[:, None] & e_mask[None, :],
                    other=0.0,
                )

                # acc[k, e] += sum_q pattern[q, k] * d_z[q, e]
                # = (pattern_tile.T @ d_z_tile): [K, E] = [K, Q] @ [Q, E]
                acc += tl.dot(tl.trans(pattern_tile), d_z_tile)

            out_ptrs = (
                out_ptr
                + batch_id * out_stride_b
                + k_offsets[:, None] * out_stride_k
                + head_id * out_stride_h
                + e_offsets[None, :] * out_stride_e
            )
            tl.store(out_ptrs, acc, mask=k_mask[:, None] & e_mask[None, :])

    _TRITON_TRIANGULAR_PATTERN_KERNEL = _triangular_pattern_kernel
    return _triangular_pattern_kernel


# --- Grouped feature-dot kernel ---------------------------------------------


_TRITON_FEATURE_DOT_KERNEL: Any | None = None

# Cached full tile map per (mlp identity, device, block_f). Each entry holds
# a weak ref to the mlp (so reuses across calls share the same cache slot),
# the GPU-resident tile->group / tile->feature-offset tensors used by the
# Triton launch, and a CPU-resident tile->position array used to binary-
# search the live-tile count for a given prefix length WITHOUT a per-call
# rebuild or extra H2D transfer.
_FEATURE_DOT_TILE_CACHE: dict[
    tuple[int, str, int],
    tuple[Any, torch.Tensor, torch.Tensor, list[int]],
] = {}


def _feature_dot_apply_triton(
    grad: torch.Tensor, mlp: LinearizedMLP, *, active_end: int | None = None
) -> torch.Tensor:
    """Drop-in for the per-position GEMM loop in ``_record_mlp_contributions_batched``.

    Falls back to the reference loop when the kernel can't apply (non-CUDA,
    missing tensorized group metadata, dtype mismatch). When the kernel does
    apply it launches one grouped GEMM for all live position groups instead
    of one cuBLAS GEMM per group.
    """
    if not _can_use_triton_feature_dot(grad, mlp):
        return _feature_dot_apply_ref(grad, mlp, active_end=active_end)

    assert isinstance(mlp.group_positions, torch.Tensor)
    assert isinstance(mlp.group_starts, torch.Tensor)
    assert isinstance(mlp.group_lengths, torch.Tensor)

    if active_end is None:
        active_end = mlp.n_active

    batch_size, prefix_len, d_model = grad.shape
    if active_end == 0:
        return torch.empty(batch_size, 0, dtype=grad.dtype, device=grad.device)

    # When ``active_end < mlp.n_active`` the tile map only covers the
    # in-prefix groups (built from prefix_len below), so every output slot
    # we allocate gets written by the kernel: ``torch.empty`` is safe.
    # When all groups are in-prefix but the LAST group sits past
    # prefix_len, we'd skip its tiles and need zero-init for the trailing
    # slots in the output. The ``needs_future_zero_fill`` test catches
    # that edge case.
    needs_future_zero_fill = active_end == mlp.n_active and mlp.position_groups[-1][0] >= prefix_len
    out = (
        torch.zeros(batch_size, active_end, dtype=grad.dtype, device=grad.device)
        if needs_future_zero_fill
        else torch.empty(batch_size, active_end, dtype=grad.dtype, device=grad.device)
    )

    block_b = _env_int("LAT_FEATURE_DOT_BLOCK_B", 16)
    block_f = _env_int("LAT_FEATURE_DOT_BLOCK_F", 32)
    block_d = _env_int("LAT_FEATURE_DOT_BLOCK_D", 64)
    tile_group_ids, tile_feature_offsets = _feature_dot_tile_map(
        mlp, block_f, prefix_len=prefix_len
    )
    if tile_group_ids.numel() == 0:
        return out

    kernel = _load_triton_feature_dot_kernel()
    grid = (
        tile_group_ids.numel(),
        triton.cdiv(batch_size, block_b),
    )
    kernel[grid](
        grad,
        mlp.W_dec_active,
        mlp.group_positions,
        mlp.group_starts,
        mlp.group_lengths,
        tile_group_ids,
        tile_feature_offsets,
        out,
        batch_size,
        d_model,
        grad.stride(0),
        grad.stride(1),
        grad.stride(2),
        mlp.W_dec_active.stride(0),
        mlp.W_dec_active.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_B=block_b,
        BLOCK_F=block_f,
        BLOCK_D=block_d,
    )
    return out


def _can_use_triton_feature_dot(grad: torch.Tensor, mlp: LinearizedMLP) -> bool:
    """True when the grouped-GEMM kernel has the tensors it needs."""
    if mlp.n_active == 0:
        return False
    group_tensors = (mlp.group_positions, mlp.group_starts, mlp.group_lengths)
    return (
        grad.is_cuda
        and mlp.W_dec_active.is_cuda
        and all(isinstance(t, torch.Tensor) and t.is_cuda for t in group_tensors)
        and grad.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and mlp.W_dec_active.dtype == grad.dtype
    )


def _feature_dot_tile_map(
    mlp: LinearizedMLP, block_f: int, *, prefix_len: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return compact feature-tile metadata for the grouped-dot kernel.

    The first implementation used a rectangular grid: ``n_groups *
    ceil(max_group_len / BLOCK_F)``. Long prompts often have one large
    position group and many tiny groups, so that grid spent most programs on
    fully masked feature tiles. This compact map launches exactly
    ``sum(ceil(group_len / BLOCK_F))`` feature tiles instead. With a causal
    token prefix, future-position groups are omitted because their
    contribution is provably zero.

    The FULL map (covering every position group) is built once per
    ``(mlp, block_f)`` and cached. Per-call prefix trimming is then a Python
    ``bisect_left`` on the CPU-resident per-tile position array plus a slice
    of the GPU tensors: no rebuild, no H2D transfer. The cache key leaves
    ``prefix_len`` out on purpose. A key with it would miss on every backward
    call and rebuild two long tensors per layer per call, which is several
    seconds of overhead on a no-cap Qwen3-4B sweep.
    """
    key = (id(mlp), str(mlp.W_dec_active.device), block_f)
    cached = _FEATURE_DOT_TILE_CACHE.get(key)
    if cached is not None:
        mlp_ref, tile_group_ids, tile_feature_offsets, tile_positions_cpu = cached
        if mlp_ref() is mlp:
            full_tile_group_ids = tile_group_ids
            full_tile_feature_offsets = tile_feature_offsets
        else:
            cached = None
    if cached is None:
        group_ids: list[int] = []
        feature_offsets: list[int] = []
        tile_positions_cpu = []
        for group_id, (pos, _start, length) in enumerate(mlp.position_groups):
            for feature_offset in range(0, length, block_f):
                group_ids.append(group_id)
                feature_offsets.append(feature_offset)
                tile_positions_cpu.append(pos)

        device = mlp.W_dec_active.device
        full_tile_group_ids = torch.tensor(group_ids, dtype=torch.long, device=device)
        full_tile_feature_offsets = torch.tensor(feature_offsets, dtype=torch.long, device=device)
        _FEATURE_DOT_TILE_CACHE[key] = (
            weakref.ref(mlp),
            full_tile_group_ids,
            full_tile_feature_offsets,
            tile_positions_cpu,
        )

    if prefix_len is None:
        return full_tile_group_ids, full_tile_feature_offsets

    # Tile positions are sorted ascending (position_groups are
    # position-sorted by construction in ``_build_position_groups``).
    # ``bisect_left`` finds the first index with ``position >= prefix_len``
    # in O(log n_tiles): that's the live-tile count.
    n_live = bisect_left(tile_positions_cpu, prefix_len)
    if n_live == len(tile_positions_cpu):
        return full_tile_group_ids, full_tile_feature_offsets
    return full_tile_group_ids[:n_live], full_tile_feature_offsets[:n_live]


def _load_triton_feature_dot_kernel() -> Any:
    """Lazily JIT-compile the grouped feature-dot kernel on first use."""
    global _TRITON_FEATURE_DOT_KERNEL
    if _TRITON_FEATURE_DOT_KERNEL is not None:
        return _TRITON_FEATURE_DOT_KERNEL

    @triton.jit
    def _feature_dot_kernel(
        grad_ptr,
        W_dec_ptr,
        group_positions_ptr,
        group_starts_ptr,
        group_lengths_ptr,
        tile_group_ids_ptr,
        tile_feature_offsets_ptr,
        out_ptr,
        # B, D and the strides are runtime args: NOT ``tl.constexpr``. Triton
        # uses constexpr values as part of the kernel binary's cache key, so
        # any change in those values forces a JIT recompile (multi-second).
        # With causal-prefix mode, ``grad`` has a different shape per
        # backward call (``prefix_len = max(inject_positions)+1`` varies),
        # which changes its strides: making strides constexpr produced
        # ~100 recompiles per attribute call. As runtime args one kernel
        # binary serves every stride combo; only ``BLOCK_*`` are constexpr.
        B,
        D,
        grad_stride_b,
        grad_stride_p,
        grad_stride_d,
        W_stride_f,
        W_stride_d,
        out_stride_b,
        out_stride_f,
        BLOCK_B: tl.constexpr,  # type: ignore[reportInvalidTypeForm]
        BLOCK_F: tl.constexpr,  # type: ignore[reportInvalidTypeForm]
        BLOCK_D: tl.constexpr,  # type: ignore[reportInvalidTypeForm]
    ):
        tile_id = tl.program_id(0)
        batch_tile = tl.program_id(1)

        group_id = tl.load(tile_group_ids_ptr + tile_id)
        feature_offset = tl.load(tile_feature_offsets_ptr + tile_id)
        pos = tl.load(group_positions_ptr + group_id)
        group_start = tl.load(group_starts_ptr + group_id)
        group_len = tl.load(group_lengths_ptr + group_id)

        b_offsets = batch_tile * BLOCK_B + tl.arange(0, BLOCK_B)
        f_offsets_in_group = feature_offset + tl.arange(0, BLOCK_F)
        f_offsets = group_start + f_offsets_in_group
        b_mask = b_offsets < B
        f_mask = f_offsets_in_group < group_len

        acc = tl.zeros((BLOCK_B, BLOCK_F), dtype=tl.float32)
        for d_start in range(0, D, BLOCK_D):
            d_offsets = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offsets < D

            grad_ptrs = (
                grad_ptr
                + b_offsets[:, None] * grad_stride_b
                + pos * grad_stride_p
                + d_offsets[None, :] * grad_stride_d
            )
            W_ptrs = W_dec_ptr + f_offsets[None, :] * W_stride_f + d_offsets[:, None] * W_stride_d

            grad_tile = tl.load(
                grad_ptrs,
                mask=b_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            W_tile = tl.load(
                W_ptrs,
                mask=d_mask[:, None] & f_mask[None, :],
                other=0.0,
            )
            acc += tl.dot(grad_tile, W_tile)

        out_ptrs = out_ptr + b_offsets[:, None] * out_stride_b + f_offsets[None, :] * out_stride_f
        tl.store(out_ptrs, acc, mask=b_mask[:, None] & f_mask[None, :])

    _TRITON_FEATURE_DOT_KERNEL = _feature_dot_kernel
    return _feature_dot_kernel


# --- Small helpers ----------------------------------------------------------


def _next_pow2(n: int) -> int:
    """Smallest power of 2 ``>= n``; Triton tile sizes must be powers of 2."""
    p = 1
    while p < n:
        p *= 2
    return p


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = int(raw)
    if value <= 0:
        raise ValueError(f"{name} must be positive; got {value}")
    return value


# --- Backend install --------------------------------------------------------


def install(primitives: Any) -> None:
    """Rebind the function pointers in ``latref.primitives`` to the triton wrappers.

    Called by ``latref.set_backend("triton")``. After installation, the
    primitives dispatch through these wrappers, which apply per-call gating
    and fall back to ref when the kernel can't run.
    """
    primitives.pattern_apply = _pattern_apply_triton
    primitives.feature_dot_apply = _feature_dot_apply_triton
