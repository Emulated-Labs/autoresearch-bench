"""Phase runners for attribution: logit attribution, feature attribution, ranking.

``_Layout`` lives here because both phase runners and graph assembly consume
it; the orchestrator constructs it but doesn't define it. ``_SparseEdgeStore``
likewise: it's the opt-in alternative to a dense ``edge_matrix`` and the
phase runners + ranker both accept it via duck-typed dispatch.

Public-to-internal flow:
  - ``_run_logit_attribution`` fills the top ``n_logits`` rows of
    ``edge_matrix`` (one row per attributed logit, possibly at different
    positions).
  - ``_run_feature_attribution`` fills the rest, greedily by partial-influence
    ranking when ``max_feature_nodes`` caps the count.
  - ``_select_next_pending`` + ``_compute_partial_influences{,_sparse}``
    implement the greedy ranking; at no-cap they short-circuit to "visit
    all in order".

The algorithmic primitives in ``latref.primitives`` see only bare tensors;
nothing about ``Target``, ``LogitNode``, or ``_ResolvedTargets`` leaks below
this file.
"""

from dataclasses import dataclass, field

import torch
from tqdm import tqdm

from latref.attribution._ranker import (
    _compute_partial_influences,
    _compute_partial_influences_dag,
    _compute_partial_influences_dag_sparse,
    _compute_partial_influences_sparse,
)
from latref.attribution._targets import _FlatActive, _ResolvedTargets
from latref.ir import LinearizedAttribution
from latref.primitives import BatchedAttributionRow, backward_inject_batch


@dataclass(frozen=True)
class _Layout:
    """Index bookkeeping for the adjacency matrix columns."""

    total_active: int
    n_layers: int
    n_pos: int
    n_logits: int

    @property
    def n_errors(self) -> int:
        return self.n_layers * self.n_pos

    @property
    def n_tokens(self) -> int:
        return self.n_pos

    @property
    def logit_offset(self) -> int:
        """Column index where logit nodes start in the unsliced adjacency."""
        return self.total_active + self.n_errors + self.n_tokens

    @property
    def total_nodes(self) -> int:
        return self.logit_offset + self.n_logits


# --- Sparse intermediate storage --------------------------------------------


@dataclass
class _SparseEdgeStore:
    """Sparse accumulator for the intermediate edge matrix.

    A CPU- or GPU-resident set of (row, col, value) triples grown one batch
    at a time. The full matrix is never materialized as dense; sparse-aware
    code (the ranker, graph assembly) calls ``to_coo()`` on demand to get a
    ``torch.sparse_coo_tensor`` of shape ``(n_rows, n_cols)``.

    Memory model: per-batch storage is three small tensors appended to
    chunk lists. Each ``(row, col)`` appears at most once because the phase
    runners write each output row exactly once. ``to_coo()`` concatenates
    the chunk lists on demand: cheap relative to the savings vs a dense
    allocation when pruning is aggressive enough to leave most entries zero.

    The store is opt-in via ``attribute_linear(sparse_edge_matrix=True,
    edge_matrix_device=...)``. Without pruning it stores MORE bytes than a
    dense matrix (per nonzero: ~16 bytes for the ``(row, col)`` index pair
    plus 4-8 for the value, vs 4 for the dense slot), so the orchestrator
    rejects that combination at validation time.
    """

    n_rows: int
    n_cols: int
    dtype: torch.dtype
    device: torch.device

    _row_chunks: list[torch.Tensor] = field(default_factory=list)
    _col_chunks: list[torch.Tensor] = field(default_factory=list)
    _val_chunks: list[torch.Tensor] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n_rows, self.n_cols)

    def add_batch(self, batch: torch.Tensor, *, row_offset: int) -> None:
        """Extract nonzero entries from a dense batch and append them.

        Args:
            batch: ``[B, n_cols]`` dense (typically post-prune) rows. Only
                nonzero entries are retained; values are cast to the
                store's ``dtype``.
            row_offset: row index in the global matrix at which this batch
                starts (``batch[i]`` lands at row ``row_offset + i``).
        """
        nz_rows, nz_cols = batch.nonzero(as_tuple=True)
        nz_vals = batch[nz_rows, nz_cols].to(self.dtype)
        self._row_chunks.append((nz_rows + row_offset).to(self.device))
        self._col_chunks.append(nz_cols.to(self.device))
        self._val_chunks.append(nz_vals.to(self.device))

    def to_coo(self) -> torch.Tensor:
        """Materialize as a coalesced ``torch.sparse_coo_tensor`` on ``self.device``.

        Returns the empty sparse tensor (shape ``(n_rows, n_cols)``, zero
        nonzeros) when nothing has been added yet.

        Always returns a coalesced tensor because every downstream consumer
        (the partial-influence ranker via ``_sparse_top_rows``, graph
        assembly via ``_compact_from_sparse``) needs ``.indices()`` /
        ``.values()`` access, which PyTorch refuses on uncoalesced sparse
        tensors. Coalescing here is cheap given the no-duplicate invariant:
        each ``(row, col)`` appears at most once across the chunk lists
        (phase runners write each output row exactly once).
        """
        if not self._row_chunks:
            return torch.sparse_coo_tensor(
                torch.empty(2, 0, dtype=torch.long, device=self.device),
                torch.empty(0, dtype=self.dtype, device=self.device),
                size=self.shape,
            ).coalesce()
        rows = torch.cat(self._row_chunks)
        cols = torch.cat(self._col_chunks)
        vals = torch.cat(self._val_chunks)
        return torch.sparse_coo_tensor(
            torch.stack([rows, cols], dim=0),
            vals,
            size=self.shape,
        ).coalesce()


class _PinnedWriteStager:
    """Pinned ring-buffer staging for async GPU->CPU edge-row writes.

    With a dense edge matrix on the CPU, a pageable D2H copy every batch
    blocks the dispatch thread. Pinning the *whole matrix* avoids that but
    page-locks O(rows x cols) host RAM (~10 GB at Qwen3-4B no-cap scale):
    unswappable, and retained across attribute calls by torch's pinned-host
    caching allocator, which accumulates across a sweep of growing sizes
    and can run a process out of memory. This stager keeps the async copy with
    a bounded pinned footprint instead: each batch lands in one of
    ``n_slots`` pinned buffers via a non-blocking D2H, and the
    pinned->pageable memcpy into the edge matrix happens on the host thread
    one ring cycle later, once the copy's recorded CUDA event has fired:
    by which point it normally has, since a full batch of backward work is
    queued behind it. Total pinned footprint: ``n_slots`` batch-row buffers
    (tens of MB), not the matrix.

    Callers must ``flush`` before any host-side read of ``edge_matrix``
    (ranker reruns, graph assembly).
    """

    def __init__(self, *, max_rows: int, n_cols: int, dtype: torch.dtype, n_slots: int = 2):
        self._buffers = [
            torch.empty(max_rows, n_cols, dtype=dtype, pin_memory=True) for _ in range(n_slots)
        ]
        self._events = [torch.cuda.Event() for _ in range(n_slots)]
        self._pending: list[tuple[int, int] | None] = [None] * n_slots
        self._next = 0

    def write(self, edge_matrix: torch.Tensor, rows_flat: torch.Tensor, *, row_offset: int) -> None:
        """Stage ``rows_flat`` (CUDA, <= max_rows) for rows starting at ``row_offset``."""
        slot = self._next
        self._next = (self._next + 1) % len(self._buffers)
        self._drain(slot, edge_matrix)
        b = rows_flat.shape[0]
        self._buffers[slot][:b].copy_(rows_flat, non_blocking=True)
        self._events[slot].record()
        self._pending[slot] = (row_offset, b)

    def flush(self, edge_matrix: torch.Tensor) -> None:
        """Complete every staged write; safe to read ``edge_matrix`` after."""
        for slot in range(len(self._buffers)):
            self._drain(slot, edge_matrix)

    def _drain(self, slot: int, edge_matrix: torch.Tensor) -> None:
        pending = self._pending[slot]
        if pending is None:
            return
        self._events[slot].synchronize()
        row_offset, b = pending
        edge_matrix[row_offset : row_offset + b] = self._buffers[slot][:b]
        self._pending[slot] = None


def _sparse_top_rows(sp: torch.Tensor, *, end: int) -> torch.Tensor:
    """Return rows ``[0, end)`` of a sparse COO tensor as a coalesced tensor.

    Filters the COO indices/values to entries with row index ``< end`` and
    rebuilds a sparse tensor of shape ``(end, sp.shape[1])``. Cheap for the
    sparse-store case where most rows have few or zero entries.

    Coalesces before returning: PyTorch flags any freshly-constructed sparse
    tensor as uncoalesced (even when the indices are in fact sorted +
    deduplicated by construction), and downstream ranker code requires
    ``.indices()`` access which only works on coalesced tensors.
    """
    indices, values = sp.indices(), sp.values()
    keep = indices[0] < end
    return torch.sparse_coo_tensor(
        indices[:, keep], values[keep], size=(end, sp.shape[1])
    ).coalesce()


# --- Phase 3: logit attribution ---------------------------------------------


def _run_logit_attribution(
    *,
    ir: LinearizedAttribution,
    resolved: _ResolvedTargets,
    edge_matrix: torch.Tensor | _SparseEdgeStore,
    row_to_node_index: torch.Tensor,
    layout: _Layout,
    batch_size: int,
    edge_magnitude_floor: float,
    max_edges_per_row: int | None,
    stager: _PinnedWriteStager | None = None,
) -> None:
    """Fill the top ``n_logits`` rows of ``edge_matrix`` with logit attributions.

    Each row's injection target is ``(position=resolved.logit_positions[i],
    layer=n_layers, vector=resolved.logit_vectors[i])``. The position field
    is per-row: different rows may target different positions, supporting
    multi-position attribution naturally.

    ``edge_magnitude_floor`` and ``max_edges_per_row`` apply per-row to the
    flattened batch before it lands in ``edge_matrix``. They preserve the
    invariant that logit rows live at indices ``[0, n_logits)`` of
    ``edge_matrix``; pruned entries are just zeros at the same positions.

    ``edge_matrix`` is either a dense ``torch.Tensor`` or a
    ``_SparseEdgeStore``; ``_write_batch`` dispatches on type.
    """
    n_logits = layout.n_logits
    device = ir.resid_0.device
    # CPU mirror of the logit positions: one D2H here so every batch below
    # can hand ``backward_inject_batch`` its prefix length as a Python int
    # instead of forcing a per-call ``.max().item()`` sync.
    logit_positions_cpu = resolved.logit_positions.cpu()

    for batch_start in range(0, n_logits, batch_size):
        batch_end = min(batch_start + batch_size, n_logits)
        b = batch_end - batch_start

        rows = backward_inject_batch(
            ir,
            inject_layers=torch.full((b,), ir.n_layers, dtype=torch.long, device=device),
            inject_positions=resolved.logit_positions[batch_start:batch_end],
            inject_vectors=resolved.logit_vectors[batch_start:batch_end],
            inject_layer_list=[ir.n_layers],
            max_inject_position=int(logit_positions_cpu[batch_start:batch_end].max()),
        )
        rows_flat = _flatten_row_to_columns(rows, layout)
        _prune_rows(rows_flat, floor=edge_magnitude_floor, max_edges=max_edges_per_row)
        _write_batch(edge_matrix, rows_flat, row_offset=batch_start, stager=stager)
        # row_to_node_index records WHICH canonical node each row represents.
        # Logit rows map to the logit columns at the right end of the
        # adjacency matrix.
        row_to_node_index[batch_start:batch_end] = (
            torch.arange(batch_start, batch_end) + layout.logit_offset
        )

    # Fence staged row writes before anyone reads the matrix host-side (the
    # feature phase may finish without running the ranker, e.g. at no-cap
    # with zero active features, so don't rely on a later flush).
    if stager is not None:
        stager.flush(edge_matrix)


# --- Phase 4: feature attribution -------------------------------------------


def _run_feature_attribution(
    *,
    ir: LinearizedAttribution,
    flat: _FlatActive,
    resolved: _ResolvedTargets,
    edge_matrix: torch.Tensor | _SparseEdgeStore,
    row_to_node_index: torch.Tensor,
    layout: _Layout,
    max_feature_nodes: int,
    batch_size: int,
    show_progress: bool,
    edge_magnitude_floor: float,
    max_edges_per_row: int | None,
    ranker: str = "dag",
    node_depths: torch.Tensor | None = None,
    stager: _PinnedWriteStager | None = None,
) -> torch.Tensor:
    """Greedy partial-influence loop. Returns indices of visited features.

    At no-cap (``max_feature_nodes == total_active``) the loop visits every
    active feature in one shot (no ranking). When capped, the partial-
    influence ranker re-scores unvisited features after each batch.

    Batching strategy: every pending block is sorted by ``(layer, position)``
    before sequential ``batch_size``-chunking. At no-cap the sort is a no-op
    (``pending = torch.where(~visited)[0]`` over a
    ``_flatten_active_features``-ordered ``flat`` is already layer/position-
    sorted).
    At cap, ``_select_next_pending`` returns features in influence order
    spanning every layer; without the sort, every batch would have
    ``max(inject_layers) ~ n_layers-1`` -> ``backward_inject_batch`` runs at
    full depth on every batch. With the sort, batches advance in layer order
    so each batch's max depth is bounded by its slice of the sorted block:
    the adaptive-depth optimization fires. Sorting within each layer by token
    position likewise keeps ``max(inject_positions)`` low so causal-prefix
    slicing in ``backward_inject_batch`` does less token-axis work.

    Greedy ranker selection is preserved: the sort doesn't change which
    features land in ``pending``, only the order they're processed within
    the block. The ``visited`` set after the block is the same regardless
    of in-block order, so the next ranker rerun sees the same edge_matrix
    content and picks the same next features.

    ``edge_magnitude_floor`` and ``max_edges_per_row`` apply per-row to the
    flattened batch before it lands in ``edge_matrix``, and therefore also
    affect the ranker on the next rerun, since its score for each unvisited
    feature aggregates the entries the pruner just zeroed.

    ``edge_matrix`` is either a dense ``torch.Tensor`` or a
    ``_SparseEdgeStore``; ``_write_batch`` and ``_select_next_pending``
    both dispatch on type.
    """
    total_active = layout.total_active
    n_logits = layout.n_logits
    ir_device = ir.resid_0.device

    # CPU mirrors of the per-feature layer/position metadata: two D2H copies
    # here (a few hundred KB) buy a sync-free batch loop below: the in-block
    # sort key and ``backward_inject_batch``'s layer-list / prefix-length
    # arguments all come from these instead of per-batch GPU reductions.
    flat_layers_cpu = flat.layers.cpu()
    flat_positions_cpu = flat.positions.cpu()

    visited = torch.zeros(total_active, dtype=torch.bool, device="cpu")
    n_visited = 0
    row_st = n_logits
    update_interval = 4  # how many batches between partial-influence re-ranks

    pbar = tqdm(
        total=max_feature_nodes,
        desc="feature attribution",
        disable=not show_progress,
    )

    try:
        while n_visited < max_feature_nodes:
            pending = _select_next_pending(
                visited=visited,
                edge_matrix=edge_matrix,
                row_to_node_index=row_to_node_index,
                resolved=resolved,
                row_st=row_st,
                total_active=total_active,
                max_feature_nodes=max_feature_nodes,
                n_visited=n_visited,
                update_interval=update_interval,
                batch_size=batch_size,
                ranker=ranker,
                node_depths=node_depths,
                stager=stager,
            )

            # At cap, ``_select_next_pending`` returns features in
            # influence order: typically spanning every layer and
            # position. Sort by ``(layer, position)`` so each backward
            # batch's ``max(inject_layers)`` and ``max(inject_positions)``
            # stay bounded by the batch's slice of the sorted block;
            # adaptive backward depth and causal prefix slicing both fire.
            #
            # At no-cap pending is already layer-major (it's
            # ``torch.where(~visited)[0]`` over a
            # ``_flatten_active_features``-ordered ``flat``), so the sort
            # would be a no-op. Skip it entirely. The sort key gathers from
            # the CPU mirrors, so cap mode costs no GPU<->CPU roundtrip either.
            is_capped = max_feature_nodes < total_active
            if is_capped and pending.numel() > 1:
                sort_key = flat_layers_cpu[pending] * ir.n_pos + flat_positions_cpu[pending]
                sort_idx = torch.argsort(sort_key, stable=True)
                pending = pending[sort_idx]

            batches = [pending[s : s + batch_size] for s in range(0, len(pending), batch_size)]

            for batch_idx in batches:
                b = batch_idx.shape[0]

                # ``flat.*`` lives on the IR device; ferry CPU indices over
                # for the backward call. Independent of where edge_matrix
                # lives. Layer list + prefix length come from the CPU
                # mirrors so the call dispatches without a device sync.
                batch_idx_ir = batch_idx.to(ir_device)
                rows = backward_inject_batch(
                    ir,
                    inject_layers=flat.layers[batch_idx_ir],
                    inject_positions=flat.positions[batch_idx_ir],
                    inject_vectors=flat.encoder_vecs[batch_idx_ir],
                    inject_layer_list=torch.unique(flat_layers_cpu[batch_idx]).tolist(),
                    max_inject_position=int(flat_positions_cpu[batch_idx].max()),
                )
                rows_flat = _flatten_row_to_columns(rows, layout)
                _prune_rows(rows_flat, floor=edge_magnitude_floor, max_edges=max_edges_per_row)
                _write_batch(edge_matrix, rows_flat, row_offset=row_st, stager=stager)
                row_to_node_index[row_st : row_st + b] = batch_idx
                visited[batch_idx] = True
                row_st += b
                n_visited += b
                pbar.update(b)
    finally:
        pbar.close()

    # Fence staged row writes: graph assembly reads the full matrix host-side.
    if stager is not None:
        stager.flush(edge_matrix)
    return torch.where(visited)[0]


def _select_next_pending(
    *,
    visited: torch.Tensor,
    edge_matrix: torch.Tensor | _SparseEdgeStore,
    row_to_node_index: torch.Tensor,
    resolved: _ResolvedTargets,
    row_st: int,
    total_active: int,
    max_feature_nodes: int,
    n_visited: int,
    update_interval: int,
    batch_size: int,
    ranker: str = "dag",
    node_depths: torch.Tensor | None = None,
    stager: _PinnedWriteStager | None = None,
) -> torch.Tensor:
    """Pick the next batch of features to attribute.

    At no-cap: return all unvisited features (no ranking work).

    At cap: rank unvisited features by expected influence on logit nodes
    given the current (partial) edge matrix, then pick the top
    ``update_interval * batch_size`` (or whatever fits under the remaining
    cap). Returns CPU long indices matching the ``visited`` / ``pending``
    consumers.

    Two ranker backends:

    - ``"power"`` (default): 128-iter power method, math-identical to
      upstream ``circuit_tracer.graph.compute_partial_influences``.
    - ``"dag"``: topological DP over the strict causal attribution DAG.
      Math-equivalent at convergence; one pass over the edges instead of
      128 iterations. Requires ``node_depths`` (built by the orchestrator).

    Dispatches on ``edge_matrix`` type: dense ``torch.Tensor`` runs the
    in-memory matmul path, ``_SparseEdgeStore`` materializes the
    written-so-far slice as a sparse tensor and runs the sparse variant.
    """
    if max_feature_nodes == total_active:
        return torch.where(~visited)[0]

    # The ranker reads rows written so far; complete staged writes first.
    if stager is not None and isinstance(edge_matrix, torch.Tensor):
        stager.flush(edge_matrix)

    device = edge_matrix.device
    row_idx_block = row_to_node_index[:row_st].to(device)
    probs = resolved.logit_probabilities.to(device=device, dtype=torch.float32)

    if ranker == "dag":
        if node_depths is None:
            raise RuntimeError("ranker='dag' requires node_depths from the orchestrator")
        row_depths_block = node_depths[row_idx_block]

    if isinstance(edge_matrix, _SparseEdgeStore):
        if edge_matrix.dtype != torch.float32:
            raise RuntimeError(
                f"partial-influence ranking requires fp32 sparse store; got {edge_matrix.dtype}"
            )
        sp_so_far = _sparse_top_rows(edge_matrix.to_coo(), end=row_st)
        if ranker == "dag":
            influences = _compute_partial_influences_dag_sparse(
                sp_so_far, probs, row_idx_block, row_depths_block
            )
        else:
            influences = _compute_partial_influences_sparse(sp_so_far, probs, row_idx_block)
    else:
        if edge_matrix.dtype != torch.float32:
            raise RuntimeError(
                f"partial-influence ranking requires fp32 edge_matrix; got {edge_matrix.dtype}"
            )
        if ranker == "dag":
            influences = _compute_partial_influences_dag(
                edge_matrix[:row_st], probs, row_idx_block, row_depths_block
            )
        else:
            influences = _compute_partial_influences(edge_matrix[:row_st], probs, row_idx_block)

    feature_rank = torch.argsort(influences[:total_active], descending=True).cpu()
    queue_size = min(update_interval * batch_size, max_feature_nodes - n_visited)
    return feature_rank[~visited[feature_rank]][:queue_size]


# --- Shared helpers ---------------------------------------------------------


def _flatten_row_to_columns(rows: BatchedAttributionRow, layout: _Layout) -> torch.Tensor:
    """Concatenate ``[features | errors | tokens | zeros]`` for each batch row.

    Output shape: ``[B, layout.total_nodes]``. The trailing logit columns are
    explicit zeros (logits have no outgoing edges), making each output row
    full-width, so ``_write_batch``'s dense copy lands on a contiguous slice
    of the edge matrix and can run as a single async D2H transfer.
    """
    batch = rows.features.shape[0]
    errors_flat = rows.errors.reshape(batch, layout.n_errors)
    logit_zeros = torch.zeros(
        batch, layout.n_logits, dtype=rows.features.dtype, device=rows.features.device
    )
    return torch.cat([rows.features, errors_flat, rows.tokens, logit_zeros], dim=1)


def _prune_rows(rows: torch.Tensor, *, floor: float, max_edges: int | None) -> None:
    """Zero small / low-rank entries from each row of ``rows`` in place.

    Two complementary policies, applied in sequence:

    - ``floor > 0``: zero every entry with ``abs() < floor``.
    - ``max_edges < n_cols``: zero every entry that isn't in the top-K by
      absolute value within its row.

    The cap is taken on whatever survived the floor. ``floor == 0`` and
    ``max_edges is None`` (or ``max_edges >= n_cols``) are both no-ops, so
    the default call ``_prune_rows(rows, floor=0.0, max_edges=None)`` leaves
    ``rows`` untouched.

    Args:
        rows: ``[B, n_cols]`` dense batch of attribution rows. Modified in
            place: callers own a fresh tensor (typically from
            ``_flatten_row_to_columns``) so the in-place write is safe.
        floor: magnitude threshold; entries strictly below are zeroed.
        max_edges: per-row cap on nonzero count by absolute value.
    """
    if floor > 0.0:
        rows.masked_fill_(rows.abs() < floor, 0.0)
    if max_edges is not None and max_edges < rows.shape[-1]:
        _, topk_idx = torch.topk(rows.abs(), max_edges, dim=-1)
        mask = torch.zeros_like(rows, dtype=torch.bool)
        mask.scatter_(-1, topk_idx, True)
        rows.masked_fill_(~mask, 0.0)


def _write_batch(
    edge_matrix: torch.Tensor | _SparseEdgeStore,
    rows_flat: torch.Tensor,
    *,
    row_offset: int,
    stager: _PinnedWriteStager | None = None,
) -> None:
    """Write a pruned full-width row batch into the edge-matrix backend.

    Dispatches on ``edge_matrix`` type: dense contiguous row-copy for
    ``torch.Tensor``, nonzero extraction into the COO accumulator for
    ``_SparseEdgeStore``. ``rows_flat`` is ``[B, total_nodes]`` from
    ``_flatten_row_to_columns`` (logit columns already zero).

    When ``stager`` is set (CPU edge matrix fed from CUDA), the dense write
    goes through the pinned ring buffer so the D2H lands async instead of
    draining the pipeline once per batch: any host-side read of the matrix
    must then ``stager.flush(...)`` first. Without a stager the plain
    assignment is already async for device-local matrices and synchronous
    (the old behavior) for pageable CPU ones.
    """
    if isinstance(edge_matrix, _SparseEdgeStore):
        edge_matrix.add_batch(rows_flat, row_offset=row_offset)
        return
    if rows_flat.dtype != edge_matrix.dtype:
        # Cast on the source device: a fused cast-and-transfer copy_
        # takes a slow synchronous path.
        rows_flat = rows_flat.to(edge_matrix.dtype)
    if stager is not None:
        stager.write(edge_matrix, rows_flat, row_offset=row_offset)
    else:
        b = rows_flat.shape[0]
        edge_matrix[row_offset : row_offset + b] = rows_flat
