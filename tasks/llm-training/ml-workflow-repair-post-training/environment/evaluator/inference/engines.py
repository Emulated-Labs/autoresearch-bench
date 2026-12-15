"""Data-parallel decoding for a judge given several GPUs: one vLLM engine per GPU, each in a process of its own whose
CUDA_VISIBLE_DEVICES names its one GPU, every engine built with the settings the client's single engine has (the
engine settings' "engines": "per_gpu", inference/engine_settings.py). The
client keeps the tokenizer, the template, the seeds and the parsing; an engine decodes the token ids and sampling
settings it is sent and returns each reply's text, token ids and finish.

Which engine decodes a request: the engine of its item (the request's id) once the item has one, so every call of an
item (each turn of an episode, each seed) decodes where its earlier turns did; an item new to the pool goes to the
engine with the fewest of the call's requests (for submit, the fewest pending), the lowest first, so a set's first
call deals its items out in turn, item i to engine i mod N. Each request keeps the seed the client gives it
(contracts.sample_seed over the run's seed, the item's id and the call's index within the item) whichever engine
decodes it. A set decoded on N engines is decoded as on one, except for which requests share a batch, which moves
long sampled replies as another host does and leaves the scores the same in expectation.

The engines are independent: none waits on another or shares state with it. A call waits for every engine it used,
so it ends with its slowest; for submit and poll each poll steps every engine with requests pending, at once.

Stdlib only here; vLLM is imported in the engines' processes.
"""

from __future__ import annotations

import multiprocessing
import os
import time
import traceback
from array import array
from collections import Counter
from types import SimpleNamespace
from typing import Any

from inference.engine_settings import visible_gpus  # noqa: F401  (the client and the judge read it here too)

STOP_WAIT_SEC = 60  # how long the engines are given to end once asked, before they are killed


def _ids(tokens: Any) -> array:
    """Token ids as a compact array: a call's prompts can hold millions of them, and a list pickles at about five
    bytes an id against four."""
    return array("i", tokens)


def _reply(generation: Any) -> tuple[str, array, str]:
    completion = generation.outputs[0]
    return completion.text, _ids(completion.token_ids), completion.finish_reason or ""


def _close(llm: Any) -> None:
    """The engine ended every way the pinned vLLM offers (as the client's Model.shutdown does), and its processes."""
    core = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
    for closer in (getattr(core, "shutdown", None), getattr(llm, "shutdown", None)):
        if callable(closer):
            try:
                closer()
            except Exception:  # noqa: BLE001  a teardown that fails must not stop the exit
                pass
    for child in multiprocessing.active_children():
        try:
            child.terminate()
        except Exception:  # noqa: BLE001
            pass


def serve(gpu: str, settings: dict[str, Any], channel: Any) -> None:
    """One engine's process: the engine built on its one GPU, then each message answered in turn until "stop".
    Every answer is ("ok", value) or ("failed", the traceback), so a failure reaches the client as the engine's own.
    Each engine keeps its compiled graphs under a cache folder of its own: the engines build the same graphs at the
    same time, and vLLM's cache is one folder per configuration, which two writers at once can leave half written."""
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    root = os.environ.get("VLLM_CACHE_ROOT") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "vllm")
    os.environ["VLLM_CACHE_ROOT"] = os.path.join(root, f"engine-gpu{gpu}")
    try:
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt

        started = time.time()
        llm = LLM(**settings)
        cache = llm.llm_engine.vllm_config.cache_config
        channel.send(("ok", {"seconds": round(time.time() - started, 1),
                             "cache_tokens": int(cache.num_gpu_blocks or 0) * int(cache.block_size)}))
    except BaseException:  # noqa: BLE001  the load's failure, reported; the client raises it
        channel.send(("failed", traceback.format_exc()[-4000:]))
        return
    while True:
        try:
            message = channel.recv()
        except (EOFError, OSError):  # the client is gone
            break
        kind = message[0]
        if kind == "stop":
            break
        try:
            if kind == "generate":
                prompts = [TokensPrompt(prompt_token_ids=ids.tolist()) for ids in message[1]]
                params = [SamplingParams(**values) for values in message[2]]
                # no progress bar: tqdm under TQDM_DISABLE reports zero elapsed time and vLLM divides by it
                channel.send(("ok", [_reply(g) for g in llm.generate(prompts, params, use_tqdm=False)]))
            elif kind == "add":
                _, engine_id, ids, values = message
                llm.llm_engine.add_request(engine_id, TokensPrompt(prompt_token_ids=ids.tolist()),
                                           SamplingParams(**values))
                channel.send(("ok", None))
            elif kind == "step":
                channel.send(("ok", [(out.request_id, _reply(out)) for out in llm.llm_engine.step() if out.finished]))
            else:
                channel.send(("failed", f"unknown message {kind!r}"))
        except BaseException:  # noqa: BLE001  the call's failure, reported; the client raises it
            channel.send(("failed", traceback.format_exc()[-4000:]))
    _close(llm)
    channel.close()
    os._exit(0)


def _completion(reply: tuple[str, array, str]) -> SimpleNamespace:
    """A reply as the client reads a vLLM completion: text, token_ids and finish_reason."""
    text, ids, finish = reply
    return SimpleNamespace(text=text, token_ids=ids.tolist(), finish_reason=finish)


class EnginePool:
    """One engine per GPU (serve), started together; generate, submit and poll split across them as the module
    says. load_seconds is the slowest engine's start, cache_tokens the engines' caches together."""

    def __init__(self, settings: dict[str, Any], gpus: list[str]) -> None:
        if not gpus:
            raise ValueError("no GPU to start an engine on")
        context = multiprocessing.get_context("spawn")  # a fresh interpreter: nothing of CUDA's carried over
        self.gpus = list(gpus)
        self.workers: list[tuple[Any, Any]] = []
        self.engine_of: dict[str, int] = {}  # each item's engine, once it has one
        self.pending: dict[str, int] = {}  # submitted requests not yet handed back by poll, and their engines
        started = time.time()
        try:
            for gpu in self.gpus:
                mine, theirs = context.Pipe()
                process = context.Process(target=serve, args=(gpu, settings, theirs), name=f"engine-gpu{gpu}")
                process.start()
                theirs.close()  # so the engine's death is an EOF here, not a wait for ever
                self.workers.append((process, mine))
            ready = [self._receive(k) for k in range(len(self.workers))]
        except BaseException:
            self.close()
            raise
        self.engine_seconds = [r["seconds"] for r in ready]
        self.load_seconds = round(time.time() - started, 1)
        self.engine_cache_tokens = [r["cache_tokens"] for r in ready]

    def __len__(self) -> int:
        return len(self.workers)

    def cache_tokens(self) -> int:
        return sum(self.engine_cache_tokens)

    def _send(self, k: int, message: tuple) -> None:
        try:
            self.workers[k][1].send(message)
        except (BrokenPipeError, OSError) as error:
            raise RuntimeError(f"the engine on GPU {self.gpus[k]} is gone ({self._exit(k)}): {error}") from None

    def _receive(self, k: int) -> Any:
        try:
            kind, value = self.workers[k][1].recv()
        except (EOFError, OSError):
            raise RuntimeError(f"the engine on GPU {self.gpus[k]} ended without an answer ({self._exit(k)})") from None
        if kind != "ok":
            raise RuntimeError(f"the engine on GPU {self.gpus[k]} failed:\n{value}")
        return value

    def _exit(self, k: int) -> str:
        process = self.workers[k][0]
        process.join(timeout=5)
        return "still running" if process.is_alive() else f"exit code {process.exitcode}"

    def _engine_for(self, item: str, load: Counter) -> int:
        """The item's engine, or for an item new to the pool the least loaded one (the lowest first), now its own."""
        k = self.engine_of.get(item)
        if k is None:
            k = min(range(len(self.workers)), key=lambda e: (load[e], e))
            self.engine_of[item] = k
        return k

    def generate(self, ids: list[str], prompts: list[list[int]], params: list[dict[str, Any]]) -> list[SimpleNamespace]:
        """One call: each request on its item's engine, the engines decoding at once; the replies in request order."""
        load = Counter(self.engine_of[i] for i in ids if i in self.engine_of)  # the call's requests already placed
        engines = []
        for item in ids:
            known = item in self.engine_of
            k = self._engine_for(item, load)
            if not known:
                load[k] += 1
            engines.append(k)
        places = {k: [i for i, e in enumerate(engines) if e == k] for k in sorted(set(engines))}
        for k, mine in places.items():
            self._send(k, ("generate", [_ids(prompts[i]) for i in mine], [params[i] for i in mine]))
        replies: list[Any] = [None] * len(ids)
        failures = []
        for k, mine in places.items():  # every engine's answer read, so none is left unread for the next call
            try:
                got = self._receive(k)
            except RuntimeError as error:
                failures.append(str(error))
                continue
            for i, reply in zip(mine, got, strict=True):
                replies[i] = _completion(reply)
        if failures:
            raise RuntimeError("\n".join(failures))
        return replies

    def submit(self, item: str, engine_id: str, prompt: list[int], params: dict[str, Any]) -> None:
        """Queue one request on its item's engine (an item new to the pool: the engine with the fewest pending)."""
        k = self._engine_for(item, Counter(self.pending.values()))
        self._send(k, ("add", engine_id, _ids(prompt), params))
        self._receive(k)
        self.pending[engine_id] = k

    def poll(self) -> list[tuple[str, SimpleNamespace]]:
        """One step of every engine with requests pending, at once: the requests that finished, (engine id, reply)."""
        engines = sorted(set(self.pending.values()))
        for k in engines:
            self._send(k, ("step",))
        done, failures = [], []
        for k in engines:
            try:
                finished = self._receive(k)
            except RuntimeError as error:
                failures.append(str(error))
                continue
            for engine_id, reply in finished:
                if self.pending.pop(engine_id, None) is not None:
                    done.append((engine_id, _completion(reply)))
        if failures:
            raise RuntimeError("\n".join(failures))
        return done

    def close(self) -> None:
        """Every engine asked to end, given STOP_WAIT_SEC, and killed after that."""
        for process, channel in self.workers:
            try:
                channel.send(("stop",))
            except (BrokenPipeError, OSError):
                pass
        deadline = time.time() + STOP_WAIT_SEC
        for process, _ in self.workers:
            process.join(timeout=max(0.0, deadline - time.time()))
        for process, channel in self.workers:
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
            channel.close()
        self.workers = []
