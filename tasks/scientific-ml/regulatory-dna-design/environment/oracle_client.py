"""The oracle object a grade hands design(): a client of the oracle service.

It has the interface of the oracle the agent develops against (varseq.oracle.Oracle): call it with
a list of sequences and it returns an array of shape (len(sequences), n_tracks). The model is in
another process, so this object carries nothing that could score a sequence without being counted,
and `used` is the service's number rather than one this process keeps.
"""

from __future__ import annotations

import json
import socket
import struct

import numpy as np

TRACKS = ("Dev", "Hk")
INPUT_LENGTH = 249


class OracleUnavailable(RuntimeError):
    """The oracle service could not be reached."""


class BudgetExceeded(RuntimeError):
    """The service refused a call because it would pass the query budget."""


def receive_exactly(connection: socket.socket, count: int) -> bytes:
    buffer = bytearray()
    while len(buffer) < count:
        chunk = connection.recv(min(65536, count - len(buffer)))
        if not chunk:
            raise OSError("the oracle service closed the connection early")
        buffer.extend(chunk)
    return bytes(buffer)


def request(socket_path: str, payload: dict, timeout: float | None = None) -> dict:
    """One request to the oracle service, and its answer. A refusal past the budget is raised as
    BudgetExceeded, so a search that overspends stops where it overspent."""
    body = json.dumps(payload).encode()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(timeout)
            connection.connect(socket_path)
            connection.sendall(struct.pack(">I", len(body)) + body)
            (length,) = struct.unpack(">I", receive_exactly(connection, 4))
            answer = json.loads(receive_exactly(connection, length).decode())
    except (OSError, struct.error, ValueError) as problem:
        raise OracleUnavailable(
            f"could not reach the oracle service at {socket_path}: {problem}"
        ) from problem

    if not answer.get("ok"):
        reason = str(answer.get("error"))
        if "budget" in reason:
            raise BudgetExceeded(reason)
        raise RuntimeError(f"the oracle service refused the call: {reason}")
    return answer


class Oracle:
    """Callable: oracle(sequences) returns an array of shape (len(sequences), n_tracks).

    `input_length`, `n_tracks` and `tracks` describe the model, and `used`, `budget` and
    `remaining` say where the call stands, so a search can pace itself.
    """

    def __init__(self, socket_path: str, info: dict) -> None:
        self._socket_path = socket_path
        self.input_length = int(info.get("input_length", INPUT_LENGTH))
        self.n_tracks = int(info.get("n_tracks", len(TRACKS)))
        self.tracks = tuple(info.get("tracks", TRACKS))
        self.budget = int(info.get("budget", 0))
        self.used = int(info.get("used", 0))

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    def refresh(self) -> int:
        """Re-read the service's count without scoring anything."""
        self.used = int(request(self._socket_path, {"op": "info"})["used"])
        return self.used

    def __call__(self, seqs, batch_size: int = 256) -> np.ndarray:
        if isinstance(seqs, str):
            raise TypeError("the oracle takes a list of sequences, not a single string")

        sequences = list(seqs)
        scores = []
        for start in range(0, len(sequences), batch_size):
            answer = request(self._socket_path,
                             {"op": "score", "seqs": sequences[start:start + batch_size]})
            self.used = int(answer["used"])
            scores.append(np.asarray(answer["scores"], dtype=np.float32))

        if not scores:
            return np.zeros((0, self.n_tracks), np.float32)
        return np.concatenate(scores, axis=0)


def connect(socket_path: str) -> Oracle:
    """A metered oracle on the service listening at `socket_path`."""
    return Oracle(socket_path, request(socket_path, {"op": "info"}))
