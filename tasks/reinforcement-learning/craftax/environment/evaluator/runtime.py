"""Reading a policy, reading a bank of worlds, and playing every world of a bank with the policy.

Standard library only, since the grading image has nothing else. A policy is a folder with
model.json and weights.bin (/app/README.md). read_policy checks it and returns the bytes it
checked, and play hands those bytes to a child process that plays the bank in C (native.c) and is
killed when it runs past its time.

The child plays with one BLAS thread and one fixed BLAS kernel (CHILD_ENV), and native.c is
compiled for the baseline x86-64 instruction set, so a policy's products are added in the same
order on every machine with FMA (glibc picks its own expf by the CPU) and a bank gives the same
score wherever it is played.
"""

import ctypes as C
from concurrent.futures import ThreadPoolExecutor
from array import array
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from config import ACTION_SIZES, BATCH, CAP, FORMAT, HIDDEN_SIZES, LAYERS, OBS  # noqa: E402
from config import WEIGHT_BOUND, WORKERS  # noqa: E402

MODEL_BYTES = 4096
MODEL_KEYS = {"version", "hidden_size", "num_layers", "sha256"}
CHILD_ENV = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "OPENBLAS_NUM_THREADS": "1",
    "OPENBLAS_CORETYPE": "Haswell",
    "OMP_NUM_THREADS": "1",
}
MAX_SEEDS = 4096


def weight_count(hidden, layers):
    """Floats in weights.bin: encoder, decoder (43 logits and the value), then each layer."""
    return (OBS + sum(ACTION_SIZES) + 1) * hidden + 3 * layers * hidden * hidden


MAX_WEIGHT_BYTES = 4 * weight_count(max(HIDDEN_SIZES), max(LAYERS))


class InvalidPolicy(ValueError):
    pass


class EvaluationTimeout(Exception):
    pass


def read_regular(name, limit, directory):
    """The bytes of `name` in the open folder `directory`: a regular file of at most `limit` bytes,
    never followed through a link and never waited on (a pipe)."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    except FileNotFoundError:
        raise InvalidPolicy(f"there is no {name}") from None
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise InvalidPolicy(f"{name} is a symbolic link") from None
        raise InvalidPolicy(f"{name} cannot be opened as a regular file ({error.strerror})") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise InvalidPolicy(f"{name} is not a regular file")
        if info.st_size > limit:
            raise InvalidPolicy(f"{name} has {info.st_size} bytes, more than the {limit} allowed")
        with os.fdopen(fd, "rb", closefd=False) as f:
            data = f.read(limit + 1)
        if len(data) > limit:
            raise InvalidPolicy(f"{name} has more than the {limit} bytes allowed")
        return data
    finally:
        os.close(fd)


def check(model, weights):
    """Why model.json and weights.bin are refused (InvalidPolicy), or the sha256 of the two."""
    if not isinstance(model, dict) or set(model) != MODEL_KEYS:
        raise InvalidPolicy(f"model.json must be an object with exactly the keys {sorted(MODEL_KEYS)}")
    if model["version"] != FORMAT:
        raise InvalidPolicy(f'model.json "version" must be "{FORMAT}"')
    hidden, layers = model["hidden_size"], model["num_layers"]
    if type(hidden) is not int or hidden not in HIDDEN_SIZES:
        raise InvalidPolicy(f'model.json "hidden_size" must be one of {list(HIDDEN_SIZES)}')
    if type(layers) is not int or layers not in LAYERS:
        raise InvalidPolicy(f'model.json "num_layers" must be one of {list(LAYERS)}')
    expected = 4 * weight_count(hidden, layers)
    if len(weights) != expected:
        raise InvalidPolicy(
            f"weights.bin has {len(weights)} bytes, and hidden_size {hidden} with num_layers "
            f"{layers} needs {expected}"
        )
    if hashlib.sha256(weights).hexdigest() != model["sha256"]:
        raise InvalidPolicy('model.json "sha256" is not the sha256 of weights.bin')
    values = array("f")
    values.frombytes(weights)
    if sys.byteorder != "little":
        values.byteswap()
    for value in values:
        if not math.isfinite(value) or abs(value) > WEIGHT_BOUND:
            raise InvalidPolicy(f"every weight must be finite and at most {WEIGHT_BOUND:g} in magnitude")
    return hashlib.sha256(json.dumps(model, sort_keys=True).encode() + weights).hexdigest()


def read_policy(path):
    """(model, weights, digest) of the policy folder `path`, or InvalidPolicy with the reason."""
    # O_NOFOLLOW alone does not refuse a linked folder under gVisor (Modal), so check first.
    if os.path.islink(os.path.normpath(path)):
        raise InvalidPolicy(f"{path} is a link, not a folder")
    try:
        directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        raise InvalidPolicy(f"there is no folder {path}") from None
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise InvalidPolicy(f"{path} is a symbolic link") from None
        raise InvalidPolicy(f"{path} cannot be opened as a folder ({error.strerror})") from None
    try:
        text = read_regular("model.json", MODEL_BYTES, directory)
        weights = read_regular("weights.bin", MAX_WEIGHT_BYTES, directory)
    finally:
        os.close(directory)
    try:
        model = json.loads(text)
    except (ValueError, RecursionError):
        raise InvalidPolicy("model.json is not JSON") from None
    return model, weights, check(model, weights)


def read_bank(path):
    """The seeds of a bank file: a JSON list of distinct integers from 0 to 2**32 - 1, one world each."""
    seeds = json.loads(Path(path).read_text())
    if (
        not isinstance(seeds, list)
        or not 1 <= len(seeds) <= MAX_SEEDS
        or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError(f"{path} is not a bank of seeds")
    return seeds


def library():
    lib = C.CDLL(str(ROOT / "build/libtask.so"))
    lib.task_vector.argtypes = [C.c_int, C.c_uint32, C.c_void_p]
    lib.task_vector.restype = C.c_void_p
    lib.task_step.argtypes = [C.c_void_p] * 6
    lib.task_step.restype = C.c_int
    lib.task_close.argtypes = [C.c_void_p]
    lib.task_close.restype = None
    lib.task_evaluate.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p] + [C.c_int] * 3
    lib.task_evaluate.argtypes += [C.c_void_p, C.c_void_p]
    lib.task_evaluate.restype = C.c_int
    lib.task_logits.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.c_int, C.c_void_p]
    lib.task_logits.restype = None
    return lib


def blas_core():
    """The BLAS kernel this process uses (CHILD_ENV fixes it)."""
    try:
        blas = C.CDLL("libopenblas.so.0")
    except OSError:
        return "unknown"
    blas.openblas_get_corename.restype = C.c_char_p
    return blas.openblas_get_corename().decode()


def play_here(weights, hidden, layers, seeds, workers=WORKERS):
    """Play each world of `seeds` to its end with the policy, in this process: the score and the
    number of actions of each episode, in the order of the seeds. Batches of BATCH worlds in the
    order of the bank, each with a network of its own, WORKERS batches at a time."""
    values = (C.c_float * (len(weights) // 4)).from_buffer_copy(weights)
    lib = library()

    def batch(start):
        part = seeds[start : start + BATCH]
        n = len(part)
        scores, lengths = (C.c_float * n)(), (C.c_int * n)()
        status = lib.task_evaluate(
            (C.c_uint32 * n)(*part), (C.c_int * n)(), n, values, hidden, layers, CAP, scores, lengths
        )
        if status == -2:
            raise RuntimeError("the network gave an output that is not finite, which WEIGHT_BOUND rules out")
        if status:
            raise RuntimeError(f"the evaluation of a batch failed with status {status}")
        return list(scores), list(lengths)

    scores, lengths = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for s, n in pool.map(batch, range(0, len(seeds), BATCH)):
            scores.extend(s)
            lengths.extend(n)
    if any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise RuntimeError("an episode's score is outside 0 to 1")
    return scores, lengths


def play(weights, hidden, layers, seeds, timeout):
    """play_here in a child process (CHILD_ENV), killed after `timeout` seconds (EvaluationTimeout).
    The scores, the actions, the seconds it took and the BLAS kernel it used."""
    header = json.dumps({"hidden": hidden, "layers": layers, "seeds": seeds}).encode()
    message = len(header).to_bytes(4, "little") + header + weights
    started = time.monotonic()
    try:
        child = subprocess.run(
            [sys.executable, "-I", "-S", str(ROOT / "runtime.py")],
            input=message,
            capture_output=True,
            env=CHILD_ENV,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise EvaluationTimeout(f"the evaluation ran past {timeout:g} seconds") from None
    seconds = time.monotonic() - started
    if child.returncode != 0:
        detail = child.stderr.decode(errors="replace")[-2000:]
        raise RuntimeError(f"the evaluation exited with status {child.returncode}: {detail}")
    result = json.loads(child.stdout)
    if len(result["scores"]) != len(seeds) or len(result["lengths"]) != len(seeds):
        raise RuntimeError("the evaluation returned another number of episodes than the bank has")
    return result["scores"], result["lengths"], seconds, result["blas"]


def summary(scores, lengths):
    """A bank's score (the mean of its episodes' scores) and the lengths of its episodes."""
    return {
        "score": math.fsum(scores) / len(scores),
        "episodes": len(scores),
        "mean_actions": sum(lengths) / len(lengths),
        "longest": max(lengths),
        "at_cap": sum(1 for n in lengths if n >= CAP),
    }


def _child():
    data = sys.stdin.buffer.read()
    size = int.from_bytes(data[:4], "little")
    header = json.loads(data[4 : 4 + size])
    weights = data[4 + size :]
    scores, lengths = play_here(weights, header["hidden"], header["layers"], header["seeds"])
    sys.stdout.write(json.dumps({"scores": scores, "lengths": lengths, "blas": blas_core()}))


if __name__ == "__main__":
    _child()
