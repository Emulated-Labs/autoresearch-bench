"""The reference library: latref, a linearized attribution tracer, behind the lat interface.

latref snapshots the model's forward pass on the prompt into an explicit linear IR (attention
patterns, norm scales and transcoder activations frozen, as circuit-tracer's replacement model
freezes them) and runs the backward sweep as plain matmuls against the snapshot instead of an
autograd backward pass per batch of source nodes. On the GPU two hot kernels run in Triton and its
memory is nearly flat in prompt length. On the CPU it runs its pure PyTorch reference kernels. The
edge matrix is built on the host, 128 source rows at a time.

latref logs how long each of its phases took on the logger `latref`. A small handler passes those
times on in the benchmark's phase format (/app/benchmark/phases.py), so every grade shows them.
latref returns a graph of its own, which `attribute_fast` hands back as the circuit_tracer Graph
circuit-tracer's `attribute` would make, with the model's config, transcoders and tokenizer.
"""

from __future__ import annotations

import logging
import re
from types import SimpleNamespace
from typing import Any

import torch

BATCH_SIZE = 128
LATREF_PHASES = {
    "forward": re.compile(r"^linearize: forward pass done in ([0-9.]+)s$"),
    "logit_attribution": re.compile(r"^logit attribution done in ([0-9.]+)s$"),
    "feature_attribution": re.compile(r"^feature attribution done in ([0-9.]+)s$"),
    "assemble": re.compile(r"^assemble done in ([0-9.]+)s$"),
}


class PhaseBridge(logging.Handler):
    """Reads latref's phase lines and logs each as `phase <name>: <seconds> s` on `lat`."""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.target = logging.getLogger("lat")

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage().strip()
        for name, pattern in LATREF_PHASES.items():
            match = pattern.match(message)
            if match:
                self.target.info("phase %s: %s s", name, match.group(1))


def report_phases() -> None:
    """Attach the bridge once to latref's logger, at INFO so its phase lines are emitted."""
    latref_logger = logging.getLogger("latref")
    if not any(isinstance(handler, PhaseBridge) for handler in latref_logger.handlers):
        latref_logger.setLevel(logging.INFO)
        latref_logger.addHandler(PhaseBridge())


def prepare(model: Any) -> Any:
    import latref

    report_phases()
    on_gpu = torch.device(model.cfg.device).type == "cuda"
    latref.set_backend("triton" if on_gpu else "ref")
    engine = latref.AttributionModel.from_circuit_tracer(model)
    return SimpleNamespace(model=model, engine=engine)


def attribute_fast(
    handle: Any,
    prompt: str | torch.Tensor | list[int],
    *,
    max_n_logits: int = 10,
    desired_logit_prob: float = 0.95,
) -> Any:
    import latref
    from circuit_tracer.attribution.targets import LogitTarget
    from circuit_tracer.graph import Graph

    result = latref.attribute_linear(
        handle.engine,
        prompt,
        max_n_logits=max_n_logits,
        desired_logit_prob=desired_logit_prob,
        batch_size=BATCH_SIZE,
        edge_matrix_device="cpu",
        show_progress=False,
    )

    model = handle.model
    logit_targets = [
        LogitTarget(token_str=node.token_str, vocab_idx=int(node.vocab_idx))
        for node in result.logit_nodes
    ]
    probabilities = [node.probability for node in result.logit_nodes]
    return Graph(
        input_string=result.input_string,
        input_tokens=result.input_tokens,
        active_features=result.active_features,
        adjacency_matrix=result.adjacency_matrix,
        cfg=model.cfg,
        selected_features=result.selected_features,
        activation_values=result.activation_values,
        logit_targets=logit_targets,
        logit_probabilities=torch.tensor(probabilities, dtype=torch.float32),
        scan_name=model.scan_name,
        vocab_size=model.tokenizer.vocab_size,
    )
