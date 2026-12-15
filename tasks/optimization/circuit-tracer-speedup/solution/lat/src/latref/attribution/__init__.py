"""End-to-end attribution: linearize -> resolve targets -> backward sweep -> assemble graph.

Public entry point: ``attribute_linear(model, prompt) -> AttributionGraph``.

Public types:

- ``LogitNode``: one attributed logit (one node in the output graph). Holds
  the decoded token string, vocab id, residual-stream position, and the
  model's softmax probability for that token at that position.
- ``Target``: input spec for attribution. Each ``Target`` covers one residual
  position; ``token_ids`` is optional: ``None`` auto-picks top-K via
  topk+cumprob, an explicit list enables counterfactual attribution.
- ``AttributionGraph``: the output, with the adjacency matrix + per-node
  metadata.

This package reimplements two pieces of ``circuit_tracer`` inline so
``src/latref/`` has zero runtime dependency on it:

- target resolution (replaces ``circuit_tracer.attribution.AttributionTargets``)
- partial-influence ranking (replaces ``circuit_tracer.graph.compute_partial_influences``)

Module layout:

- ``graph``: public dataclasses (``AttributionGraph``, ``LogitNode``,
  ``Target``) and the lazy ``to_circuit_tracer_graph`` adapter.
- ``attribute``: the ``attribute_linear`` orchestrator.
- ``_targets``: target resolution (``Target`` -> ``_ResolvedTargets``) and
  active-feature flattening.
- ``_phases``: logit + feature phase runners, partial-influence ranking,
  and the ``_Layout`` data class shared with assembly.
- ``_assemble``: graph assembly.
"""

from latref.attribution.attribute import attribute_from_linearized, attribute_linear
from latref.attribution.graph import AttributionGraph, LogitNode, Target

__all__ = [
    "AttributionGraph",
    "LogitNode",
    "Target",
    "attribute_from_linearized",
    "attribute_linear",
]
