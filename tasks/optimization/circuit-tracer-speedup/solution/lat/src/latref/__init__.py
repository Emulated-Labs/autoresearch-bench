"""lat: Linearized Attribution Tracer.

Autograd-free circuit tracing built around an explicit linearized IR.

``latref.circuit`` reads, writes and queries ``.circuit.safetensors`` artifacts
and needs only numpy and safetensors. The attribution engine
(``attribute_linear`` and friends) needs torch, and its GPU kernels need
triton.

Default workflow (95% of users)::

    import latref
    from circuit_tracer.replacement_model import ReplacementModel

    rm = ReplacementModel.from_pretrained(
        "Qwen/Qwen3-4B",
        "mwhanna/qwen3-4b-transcoders",
        dtype=torch.bfloat16,
        lazy_encoder=True,
        lazy_decoder=True,
    )
    model = latref.AttributionModel.from_circuit_tracer(rm)
    graph = latref.attribute_linear(model, "The capital of France is")

Power-user APIs (IR types, forward + backward primitives, ``linearize``,
``forward``) are exported for custom analysis but aren't required for the
default workflow.

Backend selection: lat ships with a pure-PyTorch reference backend. Hardware-
accelerated kernels are opt-in via ``latref.set_backend("triton")`` and require
triton. See ``set_backend`` for details.

Logging is via Python's standard ``logging`` module on ``logging.getLogger("latref")``;
the library never configures handlers. Set the level externally::

    logging.basicConfig(level=logging.INFO)
"""

import importlib
import sys
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    # Eager for type-checkers / IDEs; at runtime these load lazily (below) so
    # `import latref` and `import latref.circuit` stay torch-free until a heavy name
    # is actually used.
    from latref import activations
    from latref.attribution import (
        AttributionGraph,
        LogitNode,
        Target,
        attribute_from_linearized,
        attribute_linear,
    )
    from latref.circuit import Circuit, NodeKind
    from latref.ir import (
        LinearizedAttention,
        LinearizedAttribution,
        LinearizedLayer,
        LinearizedMLP,
        NormSnapshot,
    )
    from latref.linearize import AttributionModel, Transcoder, linearize
    from latref.primitives import (
        BatchedAttributionRow,
        apply_attention,
        apply_mlp,
        apply_norm,
        backward_attention,
        backward_inject_batch,
        backward_norm,
        forward,
    )

# Public name -> submodule it lives in. `latref.circuit` is light (numpy +
# safetensors); the rest pull torch, so all of them load on first access.
_LAZY: dict[str, str] = {
    "AttributionGraph": "latref.attribution",
    "LogitNode": "latref.attribution",
    "Target": "latref.attribution",
    "attribute_linear": "latref.attribution",
    "attribute_from_linearized": "latref.attribution",
    "AttributionModel": "latref.linearize",
    "Transcoder": "latref.linearize",
    "linearize": "latref.linearize",
    "LinearizedAttention": "latref.ir",
    "LinearizedAttribution": "latref.ir",
    "LinearizedLayer": "latref.ir",
    "LinearizedMLP": "latref.ir",
    "NormSnapshot": "latref.ir",
    "BatchedAttributionRow": "latref.primitives",
    "apply_attention": "latref.primitives",
    "apply_mlp": "latref.primitives",
    "apply_norm": "latref.primitives",
    "backward_attention": "latref.primitives",
    "backward_inject_batch": "latref.primitives",
    "backward_norm": "latref.primitives",
    "forward": "latref.primitives",
    "Circuit": "latref.circuit",
    "NodeKind": "latref.circuit",
}


# What the attribution engine imports; a missing one means the heavy engine names
# were used without it installed. (`latref.circuit` needs none.)
_ATTRIBUTION_DEPS = frozenset({"torch", "transformer_lens", "tqdm"})


def _missing_attribution_extra(api: str, missing: str) -> ModuleNotFoundError:
    return ModuleNotFoundError(
        f"latref.{api} needs the attribution engine, but {missing!r} is not "
        "installed. (Reading/writing circuits via `latref.circuit` does not need it.)"
    )


def __getattr__(name: str) -> Any:
    if name == "activations":
        target = "latref.activations"
    else:
        target = _LAZY.get(name)
        if target is None:
            raise AttributeError(f"module 'latref' has no attribute {name!r}")
    try:
        module = importlib.import_module(target)
    except ModuleNotFoundError as e:
        # Mirror set_backend's triton hint: turn a bare "No module named 'torch'"
        # into a message that says what needs it. Only for attribution deps: any
        # other missing module is a genuine error and propagates unchanged.
        if e.name in _ATTRIBUTION_DEPS:
            raise _missing_attribution_extra(name, e.name) from e
        raise
    value = module if name == "activations" else getattr(module, name)
    # Cache the resolution and keep ``latref.linearize`` the function. Importing
    # the ``latref.linearize`` submodule (directly, via ``latref.attribution``, or
    # via this very lookup) makes the import machinery bind the *module* onto the
    # package, which shadows the lazily-exported *function* of the same name, and
    # ``latref.linearize(...)`` would then fail with "'module' object is not
    # callable". Re-binding here restores the function whenever any lazy name
    # resolves after the submodule loaded. A process whose ONLY lat usage is a
    # direct ``from latref.linearize import ...`` followed by
    # ``latref.linearize(...)`` still sees the module, since nothing re-enters
    # this hook.
    globals()[name] = value
    linearize_module = sys.modules.get("latref.linearize")
    if linearize_module is not None and not callable(globals().get("linearize")):
        globals()["linearize"] = linearize_module.linearize
    return value


def __dir__() -> list[str]:
    return sorted(__all__)


_VALID_BACKENDS = ("ref", "triton")


def set_backend(backend: Literal["ref", "triton"]) -> None:
    """Switch the kernel backend used by ``latref.primitives``.

    ``"ref"`` (default) is the pure-PyTorch reference path: no extra
    dependencies, deterministic, runs anywhere torch runs.

    ``"triton"`` activates GPU kernels for the two hot ops in the backward
    sweep (the causal pattern reduction and the per-feature decoder dot).
    Requires the optional ``triton`` dependency.
    Each kernel falls back to the reference impl per-call when its
    preconditions (CUDA tensors, matching dtypes, causal attention) aren't
    met, so it's always safe to call the primitives after switching.

    The switch is process-wide and immediate. Call once at startup. To
    revert, call ``set_backend("ref")``.

    Args:
        backend: ``"ref"`` for pure PyTorch (default at import), ``"triton"``
            for GPU-accelerated kernels.

    Raises:
        ValueError: if ``backend`` isn't one of the supported values.
        ModuleNotFoundError: if ``backend="triton"`` but ``triton`` isn't
            installed.
    """
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"backend must be one of {_VALID_BACKENDS}; got {backend!r}")

    try:
        from latref import primitives
    except ModuleNotFoundError as e:
        if e.name in _ATTRIBUTION_DEPS:
            raise _missing_attribution_extra("set_backend", e.name) from e
        raise

    if backend == "ref":
        primitives.pattern_apply = primitives._pattern_apply_ref
        primitives.feature_dot_apply = primitives._feature_dot_apply_ref
        return

    # "triton". Importing latref._triton triggers ``import triton`` at the
    # module top; that's the load-bearing fact that keeps the default
    # ``"ref"`` backend free of any triton dependency. If the user
    # doesn't have triton installed we catch the bare ModuleNotFoundError
    # and re-raise with a message that names the package.
    try:
        from latref._triton import install
    except ModuleNotFoundError as e:
        if e.name != "triton":
            raise
        raise ModuleNotFoundError(
            "latref.set_backend('triton') requires the optional 'triton' package. "
            "The default 'ref' backend works without it."
        ) from e
    install(primitives)


__all__ = [
    "AttributionGraph",
    "AttributionModel",
    "BatchedAttributionRow",
    "Circuit",
    "LinearizedAttention",
    "LinearizedAttribution",
    "LinearizedLayer",
    "LinearizedMLP",
    "LogitNode",
    "NodeKind",
    "NormSnapshot",
    "Target",
    "Transcoder",
    "activations",
    "apply_attention",
    "apply_mlp",
    "apply_norm",
    "attribute_from_linearized",
    "attribute_linear",
    "backward_attention",
    "backward_inject_batch",
    "backward_norm",
    "forward",
    "linearize",
    "set_backend",
]
