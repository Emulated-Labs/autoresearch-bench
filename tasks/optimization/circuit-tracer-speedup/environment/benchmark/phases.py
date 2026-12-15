"""Phase times a library reports while it works, read from its log lines. They are recorded and
shown with every call, and never graded.

A library reports a phase by logging one INFO message on the logger `lat`, or on a logger under it
such as `lat.attribution`, in this form:

    phase <name>: <seconds> s

for example `logging.getLogger("lat").info("phase forward: %.3f s", seconds)`. A name is letters,
digits and underscores. A phase logged more than once in a call is added up. circuit-tracer's own
INFO lines (logger `attribution`) are read too, as the phases precompute, forward, input_vectors,
logit_attribution and feature_attribution, so a library that calls circuit-tracer reports them
without doing anything.
"""

from __future__ import annotations

import logging
import re

LIBRARY_LOGGER = "lat"
CIRCUIT_TRACER_LOGGER = "attribution"
NUMBER = r"([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)"
DOCUMENTED = re.compile(rf"^phase ([A-Za-z0-9_]+): {NUMBER} s$")
CIRCUIT_TRACER = {
    "precompute": re.compile(rf"^Precomputation completed in {NUMBER}s$"),
    "forward": re.compile(rf"^Forward pass completed in {NUMBER}s$"),
    "input_vectors": re.compile(rf"^Input vectors built in {NUMBER}s$"),
    "logit_attribution": re.compile(rf"^Logit attributions completed in {NUMBER}s$"),
    "feature_attribution": re.compile(rf"^Feature attributions completed in {NUMBER}s$"),
}


def parse(logger_name: str, message: str) -> tuple[str, float] | None:
    """The phase and its seconds in one log message, or None when the message reports no phase."""
    text = message.strip()
    if logger_name == LIBRARY_LOGGER or logger_name.startswith(LIBRARY_LOGGER + "."):
        match = DOCUMENTED.match(text)
        return (match.group(1), float(match.group(2))) if match else None
    if logger_name == CIRCUIT_TRACER_LOGGER:
        for name, pattern in CIRCUIT_TRACER.items():
            match = pattern.match(text)
            if match:
                return name, float(match.group(1))
    return None


class PhaseCapture(logging.Handler):
    """Collects the phases of the call in progress. `take()` returns them and starts over."""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.phases: dict[str, float] = {}

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001  a malformed log call is the library's, not a phase
            return
        parsed = parse(record.name, message)
        if parsed:
            name, seconds = parsed
            self.phases[name] = self.phases.get(name, 0.0) + seconds

    def take(self) -> dict[str, float]:
        phases, self.phases = self.phases, {}
        return phases


def install() -> PhaseCapture:
    """Attach a capture to the library's logger and to circuit-tracer's. circuit-tracer sets its
    logger to WARNING on every call that is not verbose, so that logger's level stays at INFO."""
    capture = PhaseCapture()
    library = logging.getLogger(LIBRARY_LOGGER)
    library.setLevel(logging.INFO)
    library.addHandler(capture)
    tracer = logging.getLogger(CIRCUIT_TRACER_LOGGER)
    tracer.setLevel(logging.INFO)
    tracer.setLevel = lambda *_: None
    tracer.addHandler(capture)
    return capture
