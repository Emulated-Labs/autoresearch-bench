"""The oracle service of a grade: the activity model in a process of its own.

    python oracle_server.py --socket <path> --budget <sequences>

grade.py starts one of these as root for one step of a grade and stops it when the step is over. It
listens on a unix socket that the step's unprivileged user can connect to, holds the model and the
count of sequences scored, and refuses the request that would take the step past its budget. So the
weights and the count are both outside the process that runs design(): a submission cannot score a
sequence without being counted, cannot read the weights or take gradients through them, and cannot
set the count back. grade.py asks this process what the step spent instead of believing a number
the step reports.

The wire protocol is the scoring service's of the agent's image, framed as a 4-byte big-endian
length and then a JSON object, so the oracle a grade hands design() behaves like the one the agent
develops against.

    {"op": "info"}                 -> {"ok": true, "used": N, "budget": B, "input_length": 249,
                                       "n_tracks": 2, "tracks": ["Dev", "Hk"]}
    {"op": "score", "seqs": [...]} -> {"ok": true, "used": N, "scores": [[f, f], ...]}
    anything else, or a request past the budget -> {"ok": false, "error": "..."}
"""

from __future__ import annotations

import argparse
import json
import os
import socketserver
import struct
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import oracle as activity  # noqa: E402

MAX_FRAME = 64 * 1024 * 1024


class Meter:
    """The count of sequences scored, kept here and nowhere else. A request that would pass the
    budget is refused rather than recorded, because in a grade there is nothing downstream to catch
    an overspend afterwards."""

    def __init__(self, budget: int) -> None:
        self.budget = budget
        self.used = 0
        self._lock = threading.Lock()

    def take(self, count: int) -> int | None:
        """The count after taking `count` sequences out of the budget, or None when that would pass
        it. Taking happens before the model runs, so a request that dies inside the model has still
        spent what it asked for."""
        with self._lock:
            if self.used + count > self.budget:
                return None
            self.used += count
            return self.used


MODEL = None
METER = None
MODEL_LOCK = threading.Lock()


def answer(request: dict) -> dict:
    """What the service answers one request."""
    operation = request.get("op")
    if operation == "info":
        return {"ok": True, "used": METER.used, "budget": METER.budget,
                "input_length": activity.INPUT_LENGTH,
                "n_tracks": MODEL.head[-1].out_features,
                "tracks": list(activity.TRACKS)}
    if operation != "score":
        return {"ok": False, "error": f"unknown op {operation!r}"}

    sequences = request.get("seqs")
    if not isinstance(sequences, list) or any(not isinstance(item, str) for item in sequences):
        return {"ok": False, "error": "seqs must be a list of strings"}
    used = METER.take(len(sequences))
    if used is None:
        return {"ok": False, "error": (
            f"query budget exhausted: {METER.used} sequences already scored, {len(sequences)} more "
            f"requested, budget {METER.budget}")}

    with MODEL_LOCK:
        scores = activity.raw_score(MODEL, sequences)
    return {"ok": True, "used": used, "scores": [[float(value) for value in row] for row in scores]}


def receive_exactly(connection, count: int) -> bytes | None:
    buffer = bytearray()
    while len(buffer) < count:
        chunk = connection.recv(min(65536, count - len(buffer)))
        if not chunk:
            return None
        buffer.extend(chunk)
    return bytes(buffer)


def send(connection, payload: dict) -> None:
    body = json.dumps(payload).encode()
    connection.sendall(struct.pack(">I", len(body)) + body)


class Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        connection = self.request
        while True:
            header = receive_exactly(connection, 4)
            if header is None:
                return
            (length,) = struct.unpack(">I", header)
            if length > MAX_FRAME:
                send(connection, {"ok": False, "error": "request too large"})
                return
            body = receive_exactly(connection, length)
            if body is None:
                return
            try:
                reply = answer(json.loads(body.decode()))
            except Exception as problem:  # noqa: BLE001  one bad client never takes the service down
                reply = {"ok": False, "error": f"{type(problem).__name__}: {problem}"}
            try:
                send(connection, reply)
            except OSError:
                return


class Service(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 64


def main() -> None:
    global MODEL, METER

    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--budget", required=True, type=int)
    arguments = parser.parse_args()

    MODEL = activity.load_model()
    METER = Meter(arguments.budget)
    # The socket is created open to every user rather than chmod'ed afterwards, so there is no
    # moment where it exists and the step that has to connect to it cannot.
    os.umask(0o000)
    service = Service(arguments.socket, Handler)

    # The socket is the only thing the unprivileged user may touch: world-writable so that it can
    # connect, while the weights and this process stay root's.
    os.chmod(arguments.socket, 0o666)
    print(f"the oracle service is listening on {arguments.socket}, budget {METER.budget}", flush=True)
    service.serve_forever()


if __name__ == "__main__":
    main()
