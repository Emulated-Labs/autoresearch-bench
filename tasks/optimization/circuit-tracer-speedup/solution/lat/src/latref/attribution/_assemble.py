"""Graph assembly: sort rows + compact feature columns + wrap in ``AttributionGraph``."""

from typing import Any

import torch

from latref.attribution._phases import _Layout, _SparseEdgeStore
from latref.attribution._targets import _FlatActive, _ResolvedTargets
from latref.attribution.graph import AttributionGraph
from latref.ir import LinearizedAttribution


def _assemble_graph(
    *,
    ir: LinearizedAttribution,
    tokenizer: Any,
    resolved: _ResolvedTargets,
    flat: _FlatActive,
    edge_matrix: torch.Tensor | _SparseEdgeStore,
    row_to_node_index: torch.Tensor,
    selected_features: torch.Tensor,
    layout: _Layout,
    max_feature_nodes: int,
) -> AttributionGraph:
    """Sort rows + compact feature columns + wrap in ``AttributionGraph``.

    Two storage backends produce the same output shape, differing only in
    how the column-compacted CPU matrix is built:

    - Dense ``torch.Tensor``: move to CPU, slice columns by
      ``selected_features``.
    - ``_SparseEdgeStore``: ``_compact_from_sparse`` materializes the COO
      indices, filters to kept columns, and scatters into the small dense
      shape: never densifying the full ``[n_rows, total_nodes]`` matrix
      (the whole point of going sparse in the first place).

    The remaining tail (row sort + final node-by-node matrix + Graph wrap)
    is identical for both backends.
    """
    n_logits = layout.n_logits
    total_active = layout.total_active
    selected_features_cpu = selected_features.cpu()
    row_to_node_index_cpu = row_to_node_index.cpu()

    if isinstance(edge_matrix, _SparseEdgeStore):
        edge_matrix_cpu = _compact_from_sparse(
            edge_matrix, selected_features_cpu, layout, max_feature_nodes
        )
    else:
        edge_matrix_cpu = edge_matrix.cpu()
        del edge_matrix
        # Column compaction: when not all features were visited, keep only
        # visited-feature columns + the non-feature columns (errors, tokens,
        # logits).
        if max_feature_nodes < total_active:
            col_read = _build_cap_mode_col_read_order(selected_features_cpu, layout)
            edge_matrix_cpu = edge_matrix_cpu[:, col_read]

    # Sort rows by canonical node index (features first by visit-order
    # mapping, then logits at the end).
    edge_matrix_cpu = edge_matrix_cpu[row_to_node_index_cpu.argsort()]

    final_node_count = edge_matrix_cpu.shape[1]
    # ``torch.empty`` + band-only zero saves writing zeros to the top and
    # bottom row blocks that get immediately overwritten. ~2 GB of redundant
    # zero-writes on Qwen3-4B at no-cap with B=128.
    full_edge_matrix = torch.empty(final_node_count, final_node_count, dtype=edge_matrix_cpu.dtype)
    full_edge_matrix[:max_feature_nodes] = edge_matrix_cpu[:max_feature_nodes]
    full_edge_matrix[max_feature_nodes:-n_logits].zero_()
    full_edge_matrix[-n_logits:] = edge_matrix_cpu[max_feature_nodes:]

    active_features = torch.stack(
        [flat.layers.cpu(), flat.positions.cpu(), flat.feature_idxs.cpu()], dim=1
    )

    return AttributionGraph(
        input_tokens=ir.input_tokens.cpu(),
        input_string=tokenizer.decode(ir.input_tokens),
        active_features=active_features,
        activation_values=flat.activations.cpu(),
        adjacency_matrix=full_edge_matrix,
        selected_features=selected_features_cpu,
        logit_nodes=resolved.logit_nodes,
    )


def _compact_from_sparse(
    store: _SparseEdgeStore,
    selected_features_cpu: torch.Tensor,
    layout: _Layout,
    max_feature_nodes: int,
) -> torch.Tensor:
    """Materialize a sparse store and column-compact-and-densify in one step.

    Critical to the sparse-storage memory story: never materializes the full
    ``[n_rows, total_nodes]`` matrix as dense: that would defeat the point
    of going sparse in the first place. Builds a column read-order matching
    the dense path's ``cat([selected_features, non_feature_cols])`` so the
    compacted output is column-aligned with the dense compaction; filters
    the sparse triples to kept columns and scatters into a dense
    ``[max_feature_nodes + n_logits, n_final_cols]`` matrix.
    """
    total_active = layout.total_active
    n_logits = layout.n_logits

    # Match the dense path's column ordering: selected_features first (in
    # visit order), then non-feature cols (errors, tokens, logits) ascending.
    if max_feature_nodes < total_active:
        col_read = _build_cap_mode_col_read_order(selected_features_cpu, layout)
    else:
        col_read = torch.arange(layout.total_nodes)
    n_final_cols = col_read.shape[0]

    # Inverse mapping: for each original column index, where does it land
    # in the compacted matrix? ``-1`` marks dropped columns.
    col_remap = torch.full((layout.total_nodes,), -1, dtype=torch.long)
    col_remap[col_read] = torch.arange(n_final_cols)

    sp = store.to_coo()  # already coalesced by _SparseEdgeStore.to_coo
    indices = sp.indices().cpu()
    values = sp.values().cpu()

    new_cols = col_remap[indices[1]]
    keep = new_cols >= 0
    new_rows = indices[0][keep]
    new_cols = new_cols[keep]
    new_vals = values[keep]

    out = torch.zeros((max_feature_nodes + n_logits, n_final_cols), dtype=values.dtype)
    out[new_rows, new_cols] = new_vals
    return out


def _build_cap_mode_col_read_order(
    selected_features_cpu: torch.Tensor, layout: _Layout
) -> torch.Tensor:
    """Column read-order for cap-mode adjacency compaction.

    Layout: visited-feature columns in visit order, followed by the
    non-feature columns (errors, tokens, logits) in their canonical
    ascending order. The dense and sparse compaction paths share this
    ordering so the resulting compacted matrices line up column-for-column.
    """
    non_feature_cols = torch.arange(layout.total_active, layout.total_nodes)
    return torch.cat([selected_features_cpu, non_feature_cols])
