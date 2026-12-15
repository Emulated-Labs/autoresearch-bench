"""The four parity tests: on each hand-built set of held_out/constructed_sets.py, a library's
partition must equal the exact reference's, point for point (cluster ids aside). grade.py runs them
on the CPU, each call in the library's own process with a limit of 120 seconds, against the
reference labels made when the image was built (make_graded_clouds.py). The sets are held out, so
what a failure shows the agent is a fixed phrase and numbers this grader counted, never text the
library wrote.
"""

from __future__ import annotations

from collections.abc import Callable

import constructed_sets
import numpy as np
from agreement import canonical_relabel, ids_in_range
from measure import held_out_failure
from sandbox import Session

CALL_LIMIT_SECONDS = 120


def run(
    session: Session, reference_for: Callable[[str], np.ndarray]
) -> tuple[int, list[str], list[str]]:
    """How many of the sets the library partitions exactly, why the others fail (for the report)
    and the library's own text of a failed call (for report.json alone)."""
    passed = 0
    failures = []
    details = []
    for name in constructed_sets.SETS:
        points = constructed_sets.generate(name)
        eps, min_samples = constructed_sets.params(name)
        result = session.evaluate(points, eps, min_samples, limit=CALL_LIMIT_SECONDS)
        if result.status == "over_limit":
            failures.append(f"{name}: the call took more than {CALL_LIMIT_SECONDS} s")
            continue
        if result.status != "ok":
            reason, detail = held_out_failure(result, "the call")
            failures.append(f"{name}: {reason}")
            details.append(f"{name}: {detail}")
            continue
        if result.labels.shape != (len(points),):
            failures.append(f"{name}: {result.labels.shape[0]} labels for {len(points)} points")
            continue
        if not ids_in_range(result.labels):
            failures.append(f"{name}: a label is neither -1 nor a cluster id from 0 to N-1")
            continue
        differ = int(
            (canonical_relabel(result.labels) != canonical_relabel(reference_for(name))).sum()
        )
        if differ:
            failures.append(
                f"{name}: the partition differs from the reference on {differ} of "
                f"{len(points)} points"
            )
            continue
        passed += 1
    return passed, failures, details
