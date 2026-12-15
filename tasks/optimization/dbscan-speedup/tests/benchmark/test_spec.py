"""The 11 spec tests of dbscan-torch, on small hand-built inputs whose float32 arithmetic is exact.
Run them on your installed library with

    python3 -m pytest -q /app/benchmark/test_spec.py

A grade runs the same cases on the CPU, with each call in the library's own process
(sandbox.py) and a limit of 60 seconds per call, and every case has to pass. Invalid input may
raise any exception.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

CALL_LIMIT_SECONDS = 60
# The most labels of a wrong answer that a message shows.
SHOWN_LABELS = 8


@dataclass(frozen=True)
class Call:
    points: np.ndarray
    eps: float
    min_samples: int


@dataclass(frozen=True)
class Outcome:
    """What one call gave: labels (as int32 on the CPU) or the type name of what it raised, and
    the dtype and device of the returned tensor."""

    labels: np.ndarray | None
    error: str | None = None
    dtype: str = ""
    device: str = ""


@dataclass(frozen=True)
class Case:
    name: str
    calls: tuple[Call, ...]
    # Why the outcomes are wrong, or None when they are right. None for a case where every call
    # must raise.
    check: Callable[[list[Outcome]], str | None] | None


def points(rows: list[list[float]]) -> np.ndarray:
    return np.array(rows, dtype=np.float32).reshape(-1, 2)


def labelled(outcome: Outcome) -> str | None:
    """Why the outcome has no labels, or None when it has. A spec test runs on a public input, so
    its message may name what the library did, cut to a stated length."""
    if outcome.error is not None:
        return f"the call raised {outcome.error[:60]}"
    if outcome.labels is None:
        return "the call returned no labels"
    return None


def raised(outcome: Outcome) -> str | None:
    return None if outcome.error is not None else "invalid input must raise"


def check_boundary(outcomes: list[Outcome]) -> str | None:
    labels = outcomes[0].labels
    if labels[0] != labels[1] or labels[0] == -1:
        return "two points exactly eps apart must be one cluster (the boundary is inclusive)"
    return None


def check_counts_self(outcomes: list[Outcome]) -> str | None:
    labels = outcomes[0].labels
    if not (labels == labels[0]).all() or labels[0] == -1:
        return "5 duplicate points with min_samples=5 must be one cluster (a point counts itself)"
    return None


def check_below_threshold(outcomes: list[Outcome]) -> str | None:
    if not (outcomes[0].labels == -1).all():
        return "4 duplicate points with min_samples=5 must all be noise"
    return None


def tie_element(b_first: bool) -> np.ndarray:
    """Two vertical chains of 5 points at x = -1 and x = +1 (centres and y = +-0.5, +-1.0) and a
    probe at the origin, exactly eps from both chain centres. With min_samples=4 the chain centres
    and the +-0.5 points are core, the chain ends are border, and the probe is a non-core point
    tied between two clusters."""
    a = points([[-1.0, y] for y in (0.0, 0.5, -0.5, 1.0, -1.0)])
    b = points([[1.0, y] for y in (0.0, 0.5, -0.5, 1.0, -1.0)])
    probe = points([[0.0, 0.0]])
    chains = [b, a] if b_first else [a, b]
    return np.concatenate([*chains, probe], axis=0)


def check_tie(outcomes: list[Outcome]) -> str | None:
    first_center, second_center, probe = 0, 5, 10
    for outcome in outcomes:
        labels = outcome.labels
        if labels[first_center] == labels[second_center]:
            return "the two chains must be different clusters"
        if labels[probe] != labels[first_center]:
            return (
                "a tied border point must join the cluster of the core point that comes first in X"
            )
    return None


def check_empty(outcomes: list[Outcome]) -> str | None:
    if outcomes[0].labels.shape != (0,):
        return f"an empty input must give 0 labels, got shape {tuple(outcomes[0].labels.shape)}"
    return None


def shown_labels(labels: np.ndarray) -> str:
    """The first few labels of a wrong answer, for a message: a library can return any number of
    them, and a message holds no more than SHOWN_LABELS."""
    more = ", ..." if labels.size > SHOWN_LABELS else ""
    return "[" + ", ".join(str(label) for label in labels[:SHOWN_LABELS].tolist()) + more + "]"


def check_single(outcomes: list[Outcome]) -> str | None:
    core, alone = outcomes
    if core.labels.tolist() != [0]:
        return f"one point with min_samples=1 must be cluster 0, got {shown_labels(core.labels)}"
    if alone.labels.tolist() != [-1]:
        return f"one point with min_samples=2 must be noise, got {shown_labels(alone.labels)}"
    return None


def check_dtype_and_device(outcomes: list[Outcome]) -> str | None:
    outcome = outcomes[0]
    if outcome.dtype != "torch.int32" or outcome.device != "cpu":
        return (
            f"labels must be an int32 CPU tensor, got {outcome.dtype[:40]} on {outcome.device[:40]}"
        )
    return None


CASES = (
    Case("boundary_inclusive", (Call(points([[0.0, 0.0], [1.0, 0.0]]), 1.0, 2),), check_boundary),
    Case(
        "min_samples_counts_self", (Call(np.zeros((5, 2), np.float32), 1.0, 5),), check_counts_self
    ),
    Case(
        "below_threshold_is_noise",
        (Call(np.zeros((4, 2), np.float32), 1.0, 5),),
        check_below_threshold,
    ),
    Case(
        "tie_breaks_to_smallest_input_index",
        (Call(tie_element(True), 1.0, 4), Call(tie_element(False), 1.0, 4)),
        check_tie,
    ),
    Case("empty_input", (Call(np.empty((0, 2), np.float32), 1.0, 5),), check_empty),
    Case(
        "single_point",
        (Call(points([[3.0, 4.0]]), 1.0, 1), Call(points([[3.0, 4.0]]), 1.0, 2)),
        check_single,
    ),
    Case(
        "output_dtype_and_device",
        (Call(np.zeros((8, 2), np.float32), 1.0, 2),),
        check_dtype_and_device,
    ),
    Case("rejects_nonfinite", (Call(points([[0.0, 0.0], [np.nan, 1.0]]), 1.0, 2),), None),
    Case("rejects_bad_shape", (Call(np.zeros((4, 4), np.float32), 1.0, 2),), None),
    Case("rejects_nonpositive_eps", (Call(np.zeros((4, 2), np.float32), 0.0, 2),), None),
    Case("rejects_min_samples_zero", (Call(np.zeros((4, 2), np.float32), 1.0, 0),), None),
)


def judge(case: Case, outcomes: list[Outcome]) -> str | None:
    """Why the case fails, or None when it passes. A case without a check expects every call to
    raise."""
    if case.check is None:
        for outcome in outcomes:
            problem = raised(outcome)
            if problem:
                return problem
        return None
    for outcome in outcomes:
        problem = labelled(outcome)
        if problem:
            return problem
    return case.check(outcomes)


def call_here(call: Call) -> Outcome:
    """One call of the installed library in this process."""
    import torch
    from dbscan_torch import dbscan2d

    try:
        labels = dbscan2d(torch.from_numpy(call.points.copy()), call.eps, call.min_samples)
    except Exception as error:  # noqa: BLE001  any exception is an answer to invalid input
        return Outcome(None, type(error).__name__)
    return Outcome(
        labels.cpu().numpy().astype(np.int32),
        dtype=str(labels.dtype),
        device=labels.device.type,
    )


@pytest.mark.parametrize("case", CASES, ids=[case.name for case in CASES])
def test_spec(case: Case) -> None:
    outcomes = [call_here(call) for call in case.calls]
    problem = judge(case, outcomes)
    assert problem is None, problem
