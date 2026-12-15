"""The measured child process: loads the model, imports the library, runs it, reports.

    <python> -I runner.py --src <library tree> --package lat --engine <this directory>
        --work <writable directory> --device cuda|cpu [--kernel-stores refused|as-allowed]

`-I` isolates the interpreter. The library enters only through the explicit sys.path insert of
--src, and only after the model is built, so the model is always built by the pinned circuit-tracer
and the grader's own modules (torch, circuit_tracer, the loader) come from the image. In the CPU
session the parent empties CUDA_VISIBLE_DEVICES, and CUDA is initialized here with no device before
the library is imported, so nothing in the process can reach the GPU afterwards. Before anything
else runs, the system calls that make a store the grader cannot see or cannot remove are refused
for this process and everything it starts (KERNEL_STORE_CALLS): a kernel-held store would outlive
the process, and a memory file on no filesystem would hold memory that nothing counts. With
`--kernel-stores refused` (a grade) a filter that cannot be installed is a fault. With `as-allowed`
(a library's author measuring on their own machine) the measuring goes on without it, and the
first reply says so. One command per line on stdin, one reply per line on the protocol stream
(library output goes to stderr):

    (at start)                                         -> BOOTED filtered|unfiltered
    MODEL <json {"threads": int, "allocator_cap_bytes": int (GPU only)}>   -> LOADED
    IMPORT                                             -> IMPORTED
    PREPARE                                            -> PREPARED
    CLEAR                                              -> READY
    CALL <json {"tokens": [ids]}>                      -> RETURNED <child wall s>
                                                          <torch peak bytes> <json phases>
    READ <json {"out": path, "sample_features": [[layer, position, feature], ...],
                "n_layers": int, "n_pos": int}>       -> SAVED
    EXIT

A call is CALL and then READ, and the parent clocks the two as one: from sending CALL, which is
the first this process hears of the prompt, to reading SAVED, when what the comparison needs of the
graph is in a file. Nothing here works on a prompt outside its clock: not before it, since the
prompt comes with CALL, and not after it, since the parent asks nothing more about that graph. The
sampled rows come with READ, so the library does not know them while it computes. The graph has to
be a circuit_tracer Graph, and its fields are fetched from it once, when attribute_fast returns,
checked, and kept: READ reads those very tensors and never asks the graph again, so a graph cannot
show one thing to the check and another to the reading. RETURNED is a diagnostic, like every
number this process reports: it splits the parent's time into the call and the reading of the
graph.

Any failure of the library is one line, `FAULT <kind> <message>`, with kind `oom` (out of GPU
memory, the cap included, or of host memory), `threads` (a Python thread the call started is still
alive when attribute_fast returns, other than torch.compile's own pool threads while they are idle,
`is_idle_inductor_thread`), `graph` (the returned object is not a graph) or `error`. The phases are
the ones the library logged during the call (phases.py). The parent holds the only clock that counts
and the only memory measure that counts (NVML on the GPU, the resident set on the CPU).
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import importlib
import json
import os
import struct
import sys
import threading
import time
import traceback
from types import SimpleNamespace
from typing import Any

# The system calls that make or use a store the grader cannot see or cannot remove, by their
# x86-64 numbers. Stores the kernel holds on after their maker has gone: System V shared memory
# (shmget 29, shmat 30, shmctl 31, shmdt 67), semaphores (semget 64, semop 65, semctl 66,
# semtimedop 220) and message queues (msgget 68, msgsnd 69, msgrcv 70, msgctl 71), POSIX message
# queues (mq_open 240 to mq_getsetattr 245) and kernel keys (add_key 248, request_key 249,
# keyctl 250). And memory files that are on no filesystem (memfd_create 319, memfd_secret 447):
# what one holds is in no process's resident set and in no filesystem's count, so the memory
# measure would miss it.
KERNEL_STORE_CALLS = (
    *(29, 30, 31, 64, 65, 66, 67, 68, 69, 70, 71, 220),
    *(240, 241, 242, 243, 244, 245, 248, 249, 250),
    *(319, 447),
)


def deny_kernel_stores() -> None:
    """Refuse, for this process and everything it starts, the system calls in KERNEL_STORE_CALLS
    and every call made through another architecture's table (which would reach the same stores
    under other numbers). A refused call fails with EPERM."""
    allow = 0x7FFF0000
    refuse = 0x00050000 | 1
    x86_64 = 0xC000003E
    load_word, jump_if_equal, jump_if_at_least, give = 0x20, 0x15, 0x35, 0x06
    count = len(KERNEL_STORE_CALLS)

    def instruction(code: int, when_true: int, when_false: int, value: int) -> bytes:
        return struct.pack("HBBI", code, when_true, when_false, value)

    # Every jump lands on the last instruction, which refuses.
    program = [
        instruction(load_word, 0, 0, 4),
        instruction(jump_if_equal, 0, count + 3, x86_64),
        instruction(load_word, 0, 0, 0),
        instruction(jump_if_at_least, count + 1, 0, 0x40000000),
    ]
    for index, number in enumerate(KERNEL_STORE_CALLS):
        program.append(instruction(jump_if_equal, count - index, 0, number))
    program.append(instruction(give, 0, 0, allow))
    program.append(instruction(give, 0, 0, refuse))

    class FilterProgram(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ushort), ("instructions", ctypes.c_void_p)]

    body = b"".join(program)
    buffer = ctypes.create_string_buffer(body, len(body))
    filter_program = FilterProgram(len(program), ctypes.addressof(buffer))
    libc = ctypes.CDLL(None, use_errno=True)
    set_no_new_privileges, set_seccomp, filter_mode = 38, 22, 2
    if libc.prctl(set_no_new_privileges, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "could not set no_new_privs")
    if libc.prctl(set_seccomp, filter_mode, ctypes.byref(filter_program), 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "could not install the system call filter")


def is_idle_inductor_thread(thread: threading.Thread) -> bool:
    """Whether a thread is one of torch.compile's own that outlive a compile by design, and has no
    work: the worker of inductor's compile thread pool (`AsyncCompile.pool`, cached for the
    process) with nothing queued and every worker idle; or the reader thread of its compile worker
    pool (`SubprocPool`, named InductorSubproc) or that pool's quiesce timer (compile_worker/
    timer.py, named subproc_worker_timer, which calls the pool's `quiesce`), with no job pending
    but inductor's warm-up (`AsyncCompile._get_ready`, a no-op submitted when the pool is first
    used and not waited for). Such a thread does nothing after the call returns, so it is not work
    the timing misses; any other thread, or one of these with work left, still has to have ended."""
    async_compile = sys.modules.get("torch._inductor.async_compile")
    if async_compile is None:
        return False
    target = getattr(thread, "_target", None)
    owner = getattr(target, "__self__", None)
    worker_timer = sys.modules.get("torch._inductor.compile_worker.timer")
    if worker_timer is not None and isinstance(owner, worker_timer.Timer):
        owner = getattr(owner.call, "__self__", None)
    subproc_pool = getattr(async_compile, "SubprocPool", None)
    if subproc_pool is not None and isinstance(owner, subproc_pool):
        warm_up = async_compile.AsyncCompile._ready_future
        with owner.futures_lock:
            return all(future is warm_up for future in owner.pending_futures.values())

    import concurrent.futures.thread as pool_threads

    if target is not pool_threads._worker:
        return False
    pool = async_compile.AsyncCompile.pool
    if pool.cache_info().currsize == 0:
        return False
    executor = thread._args[0]()
    if executor is not pool():
        return False
    return executor._work_queue.empty() and executor._idle_semaphore._value >= len(
        executor._threads
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--package", default="lat")
    parser.add_argument("--engine", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--kernel-stores", choices=["refused", "as-allowed"], default="as-allowed")
    args = parser.parse_args()
    on_gpu = args.device == "cuda"

    protocol = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    sys.stdout = os.fdopen(1, "w")

    def reply(line: str) -> None:
        protocol.write(line + "\n")
        protocol.flush()

    filtered = True
    try:
        deny_kernel_stores()
    except OSError as error:
        if args.kernel_stores == "refused":
            reply(f"FAULT setup the system call filter could not be installed: {error}")
            sys.exit(3)
        filtered = False

    sys.path.insert(0, args.engine)

    # The pinned circuit_tracer and the grader's modules load before the library joins sys.path.
    import circuit_tracer  # noqa: F401, I001
    import phases
    import torch
    from agreement import extract
    from circuit_tracer.attribution.targets import LogitTarget
    from circuit_tracer.graph import Graph
    from loading import load_model
    from tqdm import tqdm

    # The classes a returned graph is checked against, held before the library is imported.
    graph_classes = SimpleNamespace(graph=Graph, logit_target=LogitTarget)
    capture = phases.install()

    # tqdm otherwise starts a monitor thread with the first progress bar (circuit-tracer makes one
    # per call), which would outlive attribute_fast and read as work left running.
    tqdm.monitor_interval = 0

    if not on_gpu and torch.cuda.is_available():
        # CUDA is initialized now, with the parent's empty CUDA_VISIBLE_DEVICES: a device that
        # shows up here means the GPU was not hidden, which is the grader's problem.
        reply("FAULT setup the GPU is visible in the CPU session")
        sys.exit(3)

    library: Any = None
    model = None
    handle = None
    graph: Any = None
    returned: SimpleNamespace | None = None

    def fault(kind: str, error: BaseException | str) -> None:
        text = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
        if not isinstance(error, str):
            traceback.print_exc()
        reply(f"FAULT {kind} {' '.join(text.split())[:600]}")
        sys.exit(4)

    def guarded(step: Any, *arguments: Any, **keywords: Any) -> Any:
        """Run one step of the submission; out-of-memory and any other failure become a FAULT."""
        try:
            return step(*arguments, **keywords)
        except (torch.cuda.OutOfMemoryError, MemoryError) as error:
            fault("oom", error)
        except Exception as error:  # noqa: BLE001  any failure of the library is reported
            if "can't allocate memory" in str(error):  # the CPU allocator's out-of-memory error
                fault("oom", error)
            fault("error", error)

    def synchronize() -> None:
        if on_gpu:
            torch.cuda.synchronize()

    reply(f"BOOTED {'filtered' if filtered else 'unfiltered'}")
    for line in sys.stdin:
        command, _, rest = line.rstrip("\n").partition(" ")
        if command == "MODEL":
            payload = json.loads(rest)
            torch.set_num_threads(int(payload["threads"]))
            if on_gpu:
                torch.cuda.init()
                total = torch.cuda.get_device_properties(0).total_memory
                fraction = min(1.0, max(0.01, payload["allocator_cap_bytes"] / total))
                torch.cuda.set_per_process_memory_fraction(fraction)
            model = load_model(args.device)
            model.eval()
            gc.collect()
            if on_gpu:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            reply("LOADED")
        elif command == "IMPORT":
            sys.path.insert(0, os.path.join(args.src, "src"))
            sys.path.insert(0, args.src)
            library = guarded(importlib.import_module, args.package)
            reply("IMPORTED")
        elif command == "PREPARE":
            handle = guarded(library.prepare, model)
            guarded(synchronize)
            reply("PREPARED")
        elif command == "CLEAR":
            # Each call starts from what the engine holds, not from the previous graph or the
            # allocator's cache of it, so every call's peak stands on its own.
            graph = None
            returned = None
            gc.collect()
            if on_gpu:
                torch.cuda.empty_cache()
            reply("READY")
        elif command == "CALL":
            prompt = torch.tensor(json.loads(rest)["tokens"], dtype=torch.long)
            threads_before = {thread.ident for thread in threading.enumerate()}
            synchronize()
            if on_gpu:
                torch.cuda.reset_peak_memory_stats()
            capture.take()
            started = time.perf_counter()
            graph = guarded(
                library.attribute_fast,
                handle,
                prompt,
                max_n_logits=10,
                desired_logit_prob=0.95,
            )
            guarded(synchronize)
            wall_s = time.perf_counter() - started
            returned, problem = returned_graph(graph, torch, model, prompt, graph_classes)
            if problem:
                fault("graph", problem)
            left_running = [
                thread.name
                for thread in threading.enumerate()
                if thread.ident not in threads_before
                and thread.is_alive()
                and not is_idle_inductor_thread(thread)
            ]
            if left_running:
                fault("threads", f"threads still running after attribute_fast: {left_running}")
            torch_peak = torch.cuda.max_memory_reserved() if on_gpu else 0
            logged = json.dumps(capture.take(), separators=(",", ":"))
            reply(f"RETURNED {wall_s:.6f} {torch_peak} {logged}")
        elif command == "READ":
            payload = json.loads(rest)
            sample_features = torch.tensor(payload["sample_features"], dtype=torch.int64)
            with torch.no_grad():
                record = guarded(
                    extract,
                    returned,
                    sample_features,
                    payload["n_layers"],
                    payload["n_pos"],
                )
            torch.save(record, payload["out"])
            graph = None
            returned = None
            reply("SAVED")
        elif command == "EXIT":
            break
        else:
            reply(f"FAULT error unknown command {command!r}")
            sys.exit(3)


GRAPH_TENSORS = (
    "adjacency_matrix",
    "active_features",
    "selected_features",
    "activation_values",
    "logit_probabilities",
    "input_tokens",
)
GRAPH_FIELDS = (*GRAPH_TENSORS, "logit_targets", "input_string", "scan_name", "vocab_size", "cfg")


def returned_graph(
    graph: Any,
    torch: Any,
    model: Any,
    prompt: Any,
    classes: SimpleNamespace,
) -> tuple[SimpleNamespace | None, str]:
    """What a returned graph holds, each field fetched from it once, and why it is not a usable
    graph ("" when it is). It has to be a circuit_tracer Graph (the class itself, held before the
    library was imported, not a subclass) with every field as circuit-tracer fills it for this
    model and prompt: the prompt's tokens with circuit-tracer's special token first, their decoded
    string, the model's transcoders (scan_name), the tokenizer's vocabulary size, the model's
    config, and one LogitTarget per logit probability. Its tensors must be real tensors, the
    adjacency a dense one (not a subclass or a lazy view), so the graph is complete when the call
    returns. What is returned here is what gets read, so nothing the graph does when asked again
    can change it. The activation values and the logit targets are judged against circuit-tracer's
    in the comparison (agreement.py)."""
    if type(graph) is not classes.graph:
        kind = type(graph).__name__
        return None, f"attribute_fast returned a {kind}, not a circuit_tracer.graph.Graph"
    taken = {}
    for name in GRAPH_FIELDS:
        try:
            taken[name] = getattr(graph, name)
        except AttributeError:
            return None, f"the graph has no {name}"
    for name in GRAPH_TENSORS:
        if type(taken[name]) is not torch.Tensor:
            kind = type(taken[name]).__name__
            return None, f"{name} is a {kind}, not a plain torch.Tensor"
    adjacency = taken["adjacency_matrix"]
    if adjacency.layout != torch.strided or adjacency.is_meta:
        return None, "adjacency_matrix must be a dense tensor"
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        shape = tuple(adjacency.shape)
        return None, f"adjacency_matrix has shape {shape}, not a square matrix"
    if not adjacency.dtype.is_floating_point:
        return None, f"adjacency_matrix has dtype {adjacency.dtype}, not a float type"
    features = taken["active_features"]
    if features.ndim != 2 or features.shape[1] != 3 or features.layout != torch.strided:
        return None, "active_features must be an N x 3 tensor of (layer, position, feature)"
    selected = taken["selected_features"]
    whole_numbers = not (selected.dtype.is_floating_point or selected.dtype.is_complex)
    if selected.ndim != 1 or selected.layout != torch.strided or not whole_numbers:
        return None, "selected_features must be a one-dimensional tensor of whole numbers"

    activations = taken["activation_values"]
    one_per_feature = activations.ndim == 1 and activations.shape[0] == features.shape[0]
    if not (one_per_feature and activations.dtype.is_floating_point):
        return None, "activation_values must be a 1-D float tensor, one value per active feature"
    probabilities = taken["logit_probabilities"]
    if probabilities.ndim != 1 or not probabilities.dtype.is_floating_point:
        return None, "logit_probabilities must be a one-dimensional float tensor"
    targets = taken["logit_targets"]
    if type(targets) is not list or not targets or len(targets) != probabilities.shape[0]:
        return None, "logit_targets must be a list of one LogitTarget per logit probability"
    for target in targets:
        whole = type(target) is classes.logit_target and type(target.vocab_idx) is int
        if not (whole and type(target.token_str) is str):
            return (
                None,
                "every logit target must be a circuit_tracer LogitTarget(token_str, vocab_idx)",
            )

    expected_tokens = model.ensure_tokenized(prompt).to(torch.int64).cpu()
    tokens = taken["input_tokens"]
    if tokens.dtype.is_floating_point or not torch.equal(
        tokens.to(torch.int64).cpu(), expected_tokens
    ):
        return (
            None,
            "input_tokens must be the prompt as circuit-tracer tokenizes it, special token first",
        )
    if taken["input_string"] != model.tokenizer.decode(expected_tokens):
        return None, "input_string must be the decoded input_tokens, as circuit-tracer sets it"
    if taken["scan_name"] != model.scan_name:
        return None, f"scan_name must be the model's transcoders ({model.scan_name!r})"
    if taken["vocab_size"] != model.tokenizer.vocab_size:
        return None, f"vocab_size must be the tokenizer's ({model.tokenizer.vocab_size})"
    if getattr(taken["cfg"], "n_layers", None) != model.cfg.n_layers:
        return None, "cfg must be the model's config, as circuit-tracer sets it"

    vocab_ids = torch.tensor([target.vocab_idx for target in targets], dtype=torch.int64)
    return SimpleNamespace(
        adjacency_matrix=adjacency,
        active_features=features,
        selected_features=selected,
        activation_values=activations,
        logit_probabilities=probabilities,
        logit_vocab_ids=vocab_ids,
    ), ""


if __name__ == "__main__":
    main()
