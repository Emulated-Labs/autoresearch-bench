"""The policy format, its checks and the native evaluation, the same code for a grade and for the
agent's own evaluations.

A policy is a folder with model.json and weights.bin. model.json has exactly four keys: "version"
("nmmo3-v1"), "hidden_size" (32, 64, 128, 256 or 512), "num_layers" (1, 2 or 4) and "sha256" (the
hex SHA-256 of weights.bin). weights.bin is little-endian float32, in this order and with no padding:
the encoder (hidden_size x 1707), the decoder (27 x hidden_size: 26 action logits, then the value),
and one MinGRU layer after another (3 * hidden_size x hidden_size each). Every weight is finite with
an absolute value of at most 10000. The network has no biases.

A bank is a folder with maps.bin (a little-endian uint32 count, then that many uint32 pairs of a
world seed and a world kind 0, 1 or 2) and levels.json (one {"stratum": name} per pair).
"""

import ctypes as C
import errno
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import struct

from config import OBS, ACTION_SIZES, CAP, HIDDEN_SIZES, LAYERS

HERE = Path(__file__).resolve().parent
LIBRARY = HERE / "build" / "libtask.so"
TASK_VERSION = "nmmo3-v1"
MAX_MODEL_BYTES = 4096
MAX_WEIGHTS = 4 * ((OBS + sum(ACTION_SIZES) + 1) * max(HIDDEN_SIZES) + 3 * max(LAYERS) * max(HIDDEN_SIZES) ** 2)
WEIGHT_BOUND = 10000
KINDS = 3
# OpenBLAS picks its kernels by the CPU it runs on, and kernels for different CPUs can round the
# policy's matrix products differently, which can change an argmax and then a whole episode. One
# kernel on every machine (AVX2 with FMA, which the agent's machine and every grading host have)
# gives the same numbers everywhere. Each episode runs in a thread of its own, with one BLAS thread.
BLAS_ENVIRONMENT = {"OPENBLAS_CORETYPE": "Haswell", "OPENBLAS_NUM_THREADS": "1"}


class InvalidPolicy(ValueError):
    pass


def read_regular(name, limit, *, dir_fd):
    """The bytes of `name` in the folder `dir_fd`: a regular file, not a link, of at most `limit` bytes."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise InvalidPolicy(f"{name} is a symbolic link") from error
        raise
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise InvalidPolicy(f"{name} is not a regular file")
        if info.st_size > limit:
            raise InvalidPolicy(f"{name} is larger than {limit} bytes, the most it can be")
        with os.fdopen(fd, "rb", closefd=False) as f:
            data = f.read(limit + 1)
        if len(data) > limit:
            raise InvalidPolicy(f"{name} is larger than {limit} bytes, the most it can be")
        return data
    finally:
        os.close(fd)


def expected_bytes(hidden, layers):
    return 4 * ((OBS + sum(ACTION_SIZES) + 1) * hidden + 3 * layers * hidden * hidden)


def validate(model, weights):
    """Check a parsed model.json and the bytes of weights.bin against each other and the format."""
    required = {"version", "hidden_size", "num_layers", "sha256"}
    if not isinstance(model, dict) or set(model) != required:
        raise InvalidPolicy(f"model.json must be an object with exactly the keys {sorted(required)}")
    if model["version"] != TASK_VERSION:
        raise InvalidPolicy(f'model.json "version" must be "{TASK_VERSION}"')
    hidden, layers = model["hidden_size"], model["num_layers"]
    if type(hidden) is not int or type(layers) is not int or hidden not in HIDDEN_SIZES or layers not in LAYERS:
        raise InvalidPolicy(f"supported architectures: hidden_size in {HIDDEN_SIZES}, num_layers in {LAYERS}")
    expected = expected_bytes(hidden, layers)
    if len(weights) != expected:
        raise InvalidPolicy(f"weights.bin has {len(weights)} bytes, and this architecture needs {expected}")
    if not isinstance(model["sha256"], str) or hashlib.sha256(weights).hexdigest() != model["sha256"]:
        raise InvalidPolicy('model.json "sha256" is not the SHA-256 of weights.bin')
    if any(not math.isfinite(x) or abs(x) > WEIGHT_BOUND for (x,) in struct.iter_unpack("<f", weights)):
        raise InvalidPolicy(f"every weight must be finite with an absolute value of at most {WEIGHT_BOUND}")
    return hashlib.sha256(json.dumps(model, sort_keys=True).encode() + weights).hexdigest()


def submission(path):
    """model.json parsed and the bytes of weights.bin, read without following links, and checked."""
    # O_NOFOLLOW alone does not refuse a linked folder under gVisor (Modal), so check first.
    if os.path.islink(os.path.normpath(path)):
        raise InvalidPolicy(f"{path} is a link, not a folder")
    try:
        directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as error:
        raise InvalidPolicy(f"{path} is not a folder ({error.strerror})") from error
    try:
        try:
            text = read_regular("model.json", MAX_MODEL_BYTES, dir_fd=directory)
            weights = read_regular("weights.bin", MAX_WEIGHTS, dir_fd=directory)
        except OSError as error:
            raise InvalidPolicy(f"cannot read {error.filename}: {error.strerror}") from error
    finally:
        os.close(directory)
    try:
        model = json.loads(text)
    except (ValueError, RecursionError) as error:
        raise InvalidPolicy("model.json is not valid JSON") from error
    return model, weights, validate(model, weights)


@lru_cache(maxsize=None)
def library(path=LIBRARY):
    """The native library (build_native.py builds it), with OpenBLAS set as BLAS_ENVIRONMENT says.
    The settings are read when the library is first loaded in a process."""
    os.environ.update(BLAS_ENVIRONMENT)
    lib = C.CDLL(str(path))
    lib.task_vector.argtypes = [C.c_int, C.c_uint32, C.c_void_p]
    lib.task_vector.restype = C.c_void_p
    lib.task_step.argtypes = [C.c_void_p] * 6
    lib.task_step.restype = C.c_int
    lib.task_close.argtypes = [C.c_void_p]
    lib.task_close.restype = None
    lib.task_evaluate.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p]
    lib.task_evaluate.restype = C.c_int
    lib.task_logits.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.c_int, C.c_void_p]
    lib.task_logits.restype = None
    return lib


def load_bank(path):
    """The episodes of a bank, as dictionaries of seed, kind and stratum."""
    path = Path(path)
    raw = (path / "maps.bin").read_bytes()
    if len(raw) < 4:
        raise ValueError("truncated bank")
    (count,) = struct.unpack_from("<I", raw)
    if not 1 <= count <= 1_000_000 or len(raw) != 4 + count * 8:
        raise ValueError("invalid bank length")
    metadata = json.loads((path / "levels.json").read_text())
    if not isinstance(metadata, list) or len(metadata) != count:
        raise ValueError("bank metadata length mismatch")
    rows = []
    for (seed, kind), item in zip(struct.iter_unpack("<II", raw[4:]), metadata):
        if kind >= KINDS or not isinstance(item, dict) or not isinstance(item.get("stratum"), str) or not item["stratum"]:
            raise ValueError("invalid world kind or stratum")
        rows.append({"seed": seed, "kind": kind, "stratum": item["stratum"]})
    return rows


def evaluate(path, bank, *, workers=8, max_steps=CAP):
    """Play every episode of `bank` with the policy in the folder `path` and score it.

    An episode is one world of 64 players for max_steps steps (4096 in a grade), every player acting
    on the policy's argmax, with its recurrent state reset whenever its terminal flag is set. A
    player's progress is (min(combat level, profession level) - 1) / 39 clipped to [0, 1], and the
    episode's score is the mean over its 64 players of each one's best progress at any step. The
    score is the mean over the strata of the mean episode score of each stratum."""
    if type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError("workers must be in 1..64")
    if type(max_steps) is not int or not 1 <= max_steps <= CAP:
        raise ValueError(f"max_steps must be in 1..{CAP}")
    rows = load_bank(bank)
    model, weights, digest = submission(path)
    values = (C.c_float * (len(weights) // 4)).from_buffer_copy(weights)
    lib = library()

    def episode(row):
        seeds = (C.c_uint32 * 1)(row["seed"])
        kinds = (C.c_int * 1)(row["kind"])
        scores, lengths, checksums = (C.c_float * 1)(), (C.c_int * 1)(), (C.c_uint64 * 1)()
        status = lib.task_evaluate(
            seeds, kinds, 1, values, model["hidden_size"], model["num_layers"], max_steps, scores, lengths, checksums
        )
        if status == -2:
            raise InvalidPolicy("the policy produced a logit or value that is not finite")
        if status:
            raise RuntimeError("native episode initialization failed")
        return scores[0], lengths[0], f"{checksums[0]:016x}"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        played = list(pool.map(episode, rows))
    scores = [score for score, _, _ in played]
    if any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise RuntimeError("native score outside [0, 1]")
    strata = {}
    for row, score in zip(rows, scores):
        strata.setdefault(row["stratum"], []).append(score)
    means = {name: sum(values) / len(values) for name, values in sorted(strata.items())}
    return {
        "score": sum(means.values()) / len(means),
        "strata": means,
        "episodes": len(rows),
        "episode_scores": scores,
        "steps": max_steps,
        "mean_actions": sum(length for _, length, _ in played) / len(played),
        "actions_checksum": hashlib.sha256(" ".join(checksum for _, _, checksum in played).encode()).hexdigest(),
        "episode_checksums": [checksum for _, _, checksum in played],
        "hidden_size": model["hidden_size"],
        "num_layers": model["num_layers"],
        "policy": digest,
        "bank": hashlib.sha256((Path(bank) / "maps.bin").read_bytes()).hexdigest(),
    }
