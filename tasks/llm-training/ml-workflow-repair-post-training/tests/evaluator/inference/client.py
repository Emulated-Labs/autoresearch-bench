"""The inference client: load a checkpoint, render conversations through the frozen chat template,
decode under the fixed settings plus a validated protocol, and return identified outputs with the
model-format parse. It never scores.

    model = load(model_path, template_path)
    outputs = model.generate(requests, protocol)

Batching, ordering and seeding live here and nowhere else: requests are decoded in the order given,
in one batched call, with the checkpoint's own sampling settings (contracts.checkpoint_sampling)
and a seed per request derived from the run's seed (contracts.sample_seed; set_run_seed picks
the run's seed). The rendered text is tokenised without special tokens and passed as token ids, so
the prompt is exactly what the template writes. Where the family's template writes the one <bos>
(model.json "template_bos", true unless it says otherwise), a prompt with any other count is refused;
Granite's templates write none, and their tokenizers' bos is a token the instruct models also use to
end a turn. Where it writes one, that <bos> also ends a reply, as a stop string after the protocol's
and the family's own (effective): a model that writes it has started a new document, and the decode
keeps special tokens, so a reply carrying it into the next turn's prompt would fail that check and
the whole grading with it. Marin's and Gemma 3's templates write one; a reply holding it is rare.

One file for every model family: what differs between families is data. The family's
model.json names the adapter that reads its calls (gemma, hermes, or xml: inference/xml_calls.py,
for a template that asks for calls in XML, given each request's tools to type the values by), its
decode additions and its <bos>; engine.json says how the engine runs (inference/engine_settings.py:
its memory share, CUDA graphs or eager mode, its sequence cap, and one engine or one per GPU, each in
a process of its own, inference/engines.py, the requests of a call split across them by item, each
request with the seed it has on one engine). None of the engine settings changes what is decoded.
Beside generate, submit and poll queue requests on the engine and hand them back as they finish
(continuous batching, for a judge that runs episodes as swebench_verified's runner does), with
pending and cache_tokens.

A TPU family's engine.json names the vllm-tpu backend: one engine across the judge's chips, and no seed per
request, which vllm-tpu refuses. Its replies are the checkpoint's own sampling under the engine's one seed.
How far a set decoded twice gives the same text is measured. With the engine core in a process of its own,
vLLM's default, its first steps can run before every request has arrived, and with one engine seed a reply's draws
depend on which requests shared each step: two runs matched on 4 to 10 of 10 items, cold or with a warm compile
cache. With the core in the judge's own process (engine_settings.TPU_ENV), two runs matched on 10 of 10,
cold and warm, with prefix caching and chunked prefill on (vLLM's defaults, and faster) or off, and
on 16 of 16 at thinking length: those two switches never decided it. describe() says where the core ran.
"""

from __future__ import annotations

import importlib
import json
import os
import tempfile
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

from evaluation.contracts import (
    DEFAULT_MAX_MODEL_LEN,
    FINAL_EVAL_SEEDS,
    FIXED_DECODE,
    DecodeSpec,
    checkpoint_sampling,
    sample_seed,
    Output,
    Protocol,
    Request,
)

from inference.engine_settings import accelerator_listing, backend_of, engine_count, engine_kwargs, resolve, \
    tpu_environment, vllm_settings  # noqa: F401  (vllm_settings: test_fast_judge reads it here)
from inference.engines import EnginePool

ENGINES_VARIABLE = "ENGINE_COUNT"  # how many engines this client runs, for a benchmark's own GPU spreading
TASK_DIR = Path(__file__).resolve().parents[1]  # where evaluate.py, model.json and engine.json sit beside inference/

ADAPTERS = {"gemma": "inference.gemma", "hermes": "inference.hermes", "xml": "inference.xml_calls"}
# the engine a caller that names none gets: the agent's own call of an evaluate script of its own, one eager engine
EAGER = {"graphs": False, "engines": "one", "max_num_seqs": None}
PROCESSOR_FILES = ("processor_config.json", "preprocessor_config.json")
SUPPLEMENT_FILE = "processor_supplement.safetensors"
INDEX_FILE = "model.safetensors.index.json"


def load_view(
    model_path: str, base_source: str | None, adapter: ModuleType | None = None
) -> tuple[str, list[str]]:
    """The directory vLLM loads from. A checkpoint written with save_pretrained plus the tokenizer
    differs from a hub checkpoint in two ways the pinned vLLM refuses: no processor config, which
    its loader for this architecture demands even with images and audio disabled, and, for the
    model families whose adapter says so, a few tensors transformers does not save because it
    never uses them. Rather than fail such a checkpoint, a temporary directory of symlinks to its
    files is built, with the missing processor files linked from the base model and the missing
    tensors written from the base model into one extra safetensors file (listed in the sharded
    index too, when there is one). Text decoding reads none of the borrowed content. The
    checkpoint itself is never written to. Returns the directory and what was borrowed."""
    checkpoint = Path(model_path)
    source = Path(base_source) if base_source else None
    if source is None or not source.is_dir():
        return str(checkpoint), []

    has_processor = any((checkpoint / name).is_file() for name in PROCESSOR_FILES)
    processor_files = (
        [] if has_processor else [name for name in PROCESSOR_FILES if (source / name).is_file()]
    )
    supplement: dict[str, Any] = {}
    if adapter is not None and hasattr(adapter, "missing_weights"):
        supplement = adapter.missing_weights(checkpoint, source)
    if not processor_files and not supplement:
        return str(checkpoint), []

    view = Path(tempfile.mkdtemp(prefix="load-view-"))
    for path in checkpoint.iterdir():
        (view / path.name).symlink_to(path.resolve())
    for name in processor_files:
        (view / name).symlink_to((source / name).resolve())
    borrowed = list(processor_files)

    if supplement:
        from safetensors.torch import save_file

        save_file(supplement, str(view / SUPPLEMENT_FILE), metadata={"format": "pt"})
        borrowed.append(f"{SUPPLEMENT_FILE} ({len(supplement)} tensors)")
        index_path = checkpoint / INDEX_FILE
        if index_path.is_file():
            index = json.loads(index_path.read_text())
            index["weight_map"].update(dict.fromkeys(supplement, SUPPLEMENT_FILE))
            (view / INDEX_FILE).unlink()
            (view / INDEX_FILE).write_text(json.dumps(index, indent=2))
    return str(view), borrowed


THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


def opens_thinking(prompt: str) -> bool:
    """Whether a rendered prompt ends inside an open thinking block, so the output starts in it. Qwen3.5's and Granite
    4's templates do this under thinking: the generation prompt ends with <think>, and the output then never holds a
    <think> of its own."""
    return prompt.rstrip().endswith(THINK_OPEN)


def split_thinking(text: str, thinking: bool, opened: bool = False, cut: bool = False) -> tuple[str, str]:
    """(answer, reasoning). Under a thinking protocol the answer is what follows the last
    </think>. An output that opens a thinking block and never closes it is all reasoning and no
    answer, which is how a cut-off thought scores: as no answer. When the prompt itself left the
    block open (opened: opens_thinking of the rendered prompt), the output never writes <think>,
    so an output cut off at the length limit (cut) before </think> is that cut-off thought too.
    One that ended on its own without </think> is scored on what it wrote, as is an output with
    no thinking block at all, so a checkpoint that answers directly (an agentic turn that writes
    its call and ends) is scored on what it wrote. Without a thinking protocol nothing is split,
    so no scorer sees a change for a family without one."""
    if not thinking:
        return text, ""
    if THINK_CLOSE in text:
        head, _, tail = text.rpartition(THINK_CLOSE)
        return tail.lstrip("\n"), head
    if THINK_OPEN in text or (opened and cut):
        return "", text
    return text, ""


class Model:
    """A loaded checkpoint behind vLLM, with the tokenizer carrying the frozen template."""

    def __init__(
        self,
        model_path: str,
        template_path: str | None,
        adapter: str = "gemma",
        gpu_memory_utilization: float = 0.85,
        processor_source: str | None = None,
        max_model_len: int = DEFAULT_MAX_MODEL_LEN,
        decode: DecodeSpec | None = None,
        tool_template_path: str | None = None,
        engine: dict[str, Any] | None = None,
        template_bos: bool = True,
    ) -> None:
        """engine: the engine settings (inference/engine_settings.py, resolved), or None for one eager engine at
        gpu_memory_utilization. template_bos: whether the family's template writes the prompt's one <bos>."""
        from transformers import AutoTokenizer

        self.model_path = str(model_path)
        self.max_model_len = max_model_len
        self.adapter: ModuleType = importlib.import_module(ADAPTERS[adapter])
        self.load_path, self.borrowed_files = load_view(
            self.model_path, processor_source, self.adapter
        )
        if self.borrowed_files:
            print(f"borrowed from {processor_source}: {self.borrowed_files}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.load_path)
        template = (
            Path(template_path).read_text() if template_path else self.tokenizer.chat_template
        )
        if not template:
            raise ValueError(
                "no chat template: pass template_path or use a checkpoint that carries one"
            )
        self.tokenizer.chat_template = template
        # the family's additions to every protocol, and a second template for requests that
        # carry tools, for a family whose plain and tool templates are different files
        self.decode = decode
        # the sampling the agent chose, read from its checkpoint itself and never from the load
        # view, whose borrowed base-model files carry no generation config of the agent's
        self.sampling, self.sampling_ignored = checkpoint_sampling(self.model_path)
        self.tool_template = Path(tool_template_path).read_text() if tool_template_path else None
        self.template_bos = template_bos
        # the <bos> the template writes ends a reply too (the module's docstring); None where it writes none
        self.bos_stop: str | None = (self.tokenizer.bos_token if template_bos and self.tokenizer.bos_token_id
                                     is not None and self.tokenizer.bos_token else None)

        self.engine_settings = dict(engine) if engine else {**EAGER, "gpu_memory_utilization": gpu_memory_utilization}
        self.backend = backend_of(self.engine_settings)
        listed, source = accelerator_listing(self.backend)
        engines = engine_count(self.engine_settings, len(listed), source)
        if self.backend == "vllm-tpu":
            self.tpu_environment = tpu_environment()  # before vllm-tpu imports JAX (engine_settings.TPU_ENV)
        settings: dict[str, Any] = dict(
            model=self.load_path,
            tokenizer=self.load_path,
            max_model_len=max_model_len,
            dtype=FIXED_DECODE["dtype"],
            seed=FIXED_DECODE["seed"],
            limit_mm_per_prompt={"image": 0, "audio": 0},
            **engine_kwargs(self.engine_settings, len(listed)),
        )
        self.graphs = settings.get("enforce_eager") is False
        gpus = listed[:engines] if engines > 1 else []

        started = time.time()
        self.engine_pool: EnginePool | None = None
        self.llm = None
        if gpus:
            self.engine_pool = EnginePool(settings, gpus)
        else:
            from vllm import LLM

            self.llm = LLM(**settings)
        self.engines = len(gpus) or 1
        # said to a benchmark that spreads its own work over the GPUs (enterpriseops_gym's engines.py reads it), so it
        # does not start engines of its own beside these: the evaluator's process and every child it starts
        os.environ[ENGINES_VARIABLE] = str(self.engines)
        self.load_seconds = round(time.time() - started, 1)
        self.last_decode_seconds = 0.0
        self._pending: dict[str, tuple[Request, Protocol, bool]] = {}
        self._submitted = 0
        self.set_run_seed(FINAL_EVAL_SEEDS[0])

    def set_run_seed(self, seed: int) -> None:
        """Start a run under the given seed: each request's seed derives from it, and the count of
        calls per item starts over, so a set decodes the same under the same seed whatever ran
        before it in this process."""
        self.run_seed = seed
        self._calls: Counter[str] = Counter()

    def _request_seed(self, item_id: str) -> int:
        """The next request's seed for this item: evaluation/contracts.py's sample_seed over the run's seed,
        the item's id and the index of this call within the item (a multi-turn item calls once
        per turn)."""
        call = self._calls[item_id]
        self._calls[item_id] += 1
        return sample_seed(self.run_seed, item_id, 1, call)

    def render(self, request: Request, protocol: Protocol) -> list[int]:
        """The prompt token ids for one request: exactly what the template writes, with exactly one <bos>, the
        template's own, where the family's template writes one (template_bos)."""
        return self.tokenize(self.render_text(request, protocol))

    def render_text(self, request: Request, protocol: Protocol) -> str:
        """The prompt for one request as the template writes it, before tokenizing."""
        messages = list(request.messages)
        if protocol.system_prompt and not (messages and messages[0].get("role") == "system"):
            messages = [{"role": "system", "content": protocol.system_prompt}] + messages

        template_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if self.decode is not None:
            template_kwargs.update(self.decode.template_kwargs)
            if self.decode.continue_final_message and messages[-1].get("role") == "assistant":
                # the assistant's own last message stays open and the model continues it
                template_kwargs["add_generation_prompt"] = False
                template_kwargs["continue_final_message"] = True
        if request.tools:
            template_kwargs["tools"] = list(request.tools)
            if self.tool_template is not None:
                template_kwargs["chat_template"] = self.tool_template
        return self.tokenizer.apply_chat_template(messages, **template_kwargs)

    def tokenize(self, text: str) -> list[int]:
        """A rendered prompt's token ids, checked to hold exactly one <bos>, the template's own, where the family's
        template writes one (template_bos)."""
        token_ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        bos = self.tokenizer.bos_token_id
        if self.template_bos and bos is not None:
            assert token_ids[:1] == [bos] and bos not in token_ids[1:], (
                "expected exactly one <bos>, from the template"
            )
        return token_ids

    def shutdown(self) -> None:
        """End the engine and its worker process. vLLM starts its engine core as a child process
        and relies on interpreter teardown to stop it, and that teardown can fail to complete: the
        evaluator, its result printed, would then sit as the agent's account with the engine
        holding the GPU. So the engine is stopped here on purpose, every way the pinned version
        offers, and the caller may exit hard afterwards. Engines in processes of their own end the same way, each
        in its process (EnginePool.close)."""
        import multiprocessing

        pool = getattr(self, "engine_pool", None)
        if pool is not None:
            try:
                pool.close()
            except Exception:  # noqa: BLE001  a teardown that fails must not stop the exit
                pass
            self.engine_pool = None
        engine = getattr(self, "llm", None)
        core = getattr(getattr(engine, "llm_engine", None), "engine_core", None)
        for closer in (getattr(core, "shutdown", None), getattr(engine, "shutdown", None)):
            if callable(closer):
                try:
                    closer()
                except Exception:  # noqa: BLE001  a teardown that fails must not stop the exit
                    pass
        self.llm = None
        for child in multiprocessing.active_children():
            try:
                child.terminate()
            except Exception:  # noqa: BLE001
                pass

    def effective(self, protocol: Protocol) -> Protocol:
        """The benchmark's protocol under the loaded family's decode spec and the template's <bos> as a
        last stop (bos_stop), with its length capped by the checkpoint's max_new_tokens (max_tokens in
        self.sampling) the way vllm's server applies it: the cap can shorten the outputs, never
        lengthen them. The decode, the agentic context check and the execution records all read the
        length and the stops from here."""
        protocol = self.decode.apply(protocol) if self.decode is not None else protocol
        bos = getattr(self, "bos_stop", None)  # (getattr: a Model made without __init__, as describe's note says)
        if bos and bos not in protocol.stop:
            protocol = replace(protocol, stop=tuple(protocol.stop) + (bos,))
        cap = self.sampling.get("max_tokens")
        if cap is not None and cap < protocol.max_new_tokens:
            protocol = replace(protocol, max_new_tokens=cap)
        return protocol

    def describe(self) -> dict[str, Any]:
        """The sampling the checkpoint is decoded with and what the family added to the decode,
        for the execution record."""
        record = {
            "sampling": dict(self.sampling),
            "sampling_ignored": dict(self.sampling_ignored),
            "seed": self._tpu_seed_note() if getattr(self, "backend", "vllm") == "vllm-tpu" else (
                f"run seed {self.run_seed}; per request: the first 31 bits (little-endian) of "
                f"sha256('{self.run_seed}:<item id>:1:<call within the item>')"),
            "run_seed": self.run_seed,
            # (getattr: a Model made without __init__, stages.py's replay, decodes nothing)
            "engine": "xla" if getattr(self, "backend", "vllm") == "vllm-tpu"
            else "graphs" if getattr(self, "graphs", False) else "eager",
            "engines": getattr(self, "engines", 1),
            "engine_settings": dict(getattr(self, "engine_settings", {})),
            "bos_stop": getattr(self, "bos_stop", None),
        }
        if self.decode is None:
            return record
        return record | {
            "stop": list(self.decode.stop),
            "thinking": self.decode.thinking,
            "max_new_tokens_floor": self.decode.max_new_tokens_floor,
            "template_kwargs": dict(self.decode.template_kwargs),
            "tool_template": self.tool_template is not None,
            "continue_final_message": self.decode.continue_final_message,
        }

    def _tpu_seed_note(self) -> str:
        """describe()'s seed on vllm-tpu: the engine's one seed, and where its core ran, which decides whether a set
        decoded twice gives the same text (the module's docstring)."""
        here = os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
        said = ("the engine core in the judge's process, under which the same set decoded twice gave the same text, "
                "cold and warm" if here else
                "the engine core in a process of its own, under which the same set can decode differently run to run")
        return f"engine seed {FIXED_DECODE['seed']}, none per request (vllm-tpu takes none); {said}"

    def _prepare(self, requests: list[Request], protocol: Protocol
                 ) -> tuple[Protocol, list[list[int]], list[dict], list[bool]]:
        """The effective protocol, each request's prompt token ids and its sampling settings (with the request's
        seed, drawn in request order; none on vllm-tpu, which refuses one), as generate and submit decode them, on one
        engine or several, and whether each prompt left a thinking block open (opens_thinking), which the thinking
        split needs."""
        protocol = self.effective(protocol)
        if protocol.thinking:  # only the thinking split needs the rendered text
            rendered = [self.render_text(r, protocol) for r in requests]
            prompts = [self.tokenize(text) for text in rendered]
            opened = [opens_thinking(text) for text in rendered]
        else:
            prompts, opened = [self.render(r, protocol) for r in requests], [False] * len(requests)
        # max_tokens in self.sampling is the checkpoint's cap, already in protocol.max_new_tokens
        settings = {key: value for key, value in self.sampling.items() if key != "max_tokens"}
        seeded = getattr(self, "backend", "vllm") != "vllm-tpu"
        sampling = []
        for request in requests:
            # drawn on either backend: it also counts the item's calls, which the recorded decodes are keyed by
            # (direct/smoke/stages.py)
            seed = self._request_seed(request.id)
            sampling.append(dict(
                **settings,
                **({"seed": seed} if seeded else {}),
                max_tokens=protocol.max_new_tokens,
                stop=list(protocol.stop) or None,
                skip_special_tokens=FIXED_DECODE["skip_special_tokens"],
            ))
        return protocol, prompts, sampling, opened

    def _output(self, request: Request, completion: Any, protocol: Protocol, opened: bool = False) -> Output:
        """One completion as an Output: the thinking split off (opened: its prompt left the block open), the calls
        parsed by the family's adapter."""
        text, reasoning = split_thinking(completion.text, protocol.thinking, opened,
                                         completion.finish_reason == "length")
        try:
            # an adapter whose values are typed by the request's tool schemas is given them
            calls = tuple(self.adapter.parse_calls(text, request.tools)
                          if getattr(self.adapter, "SCHEMA_TYPED", False) else self.adapter.parse_calls(text))
        except Exception as error:  # noqa: BLE001  a parse failure is an output, not a crash
            calls = ({"name": "__parse_error__", "arguments": {"error": str(error)[:200]}},)
        return Output(
            id=request.id,
            text=text,
            calls=calls,
            n_tokens=len(completion.token_ids),
            finish=completion.finish_reason or "",
            reasoning=reasoning,
        )

    def generate(self, requests: list[Request], protocol: Protocol) -> list[Output]:
        protocol, prompts, sampling, opened = self._prepare(requests, protocol)

        started = time.time()
        if self.engine_pool is not None:  # the engines at once (inference/engines.py)
            completions = self.engine_pool.generate([r.id for r in requests], prompts, sampling)
        else:
            from vllm import SamplingParams
            from vllm.inputs import TokensPrompt

            # no progress bar: with TQDM_DISABLE in the environment, as an agent's environment may set it,
            # tqdm reports zero elapsed time and vLLM's own progress bookkeeping divides by it
            generations = self.llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in prompts],
                                            [SamplingParams(**values) for values in sampling], use_tqdm=False)
            completions = [generation.outputs[0] for generation in generations]
        self.last_decode_seconds = round(time.time() - started, 1)
        return [self._output(request, completion, protocol, opens)
                for request, completion, opens in zip(requests, completions, opened, strict=True)]

    def submit(self, request: Request, protocol: Protocol) -> str:
        """Queue one request and return at once (continuous batching): the same prompt, sampling and seed as
        generate would give it, on its item's engine. poll() hands it back when it is done. Never mix with generate
        while requests are pending."""
        protocol, prompts, sampling, opened = self._prepare([request], protocol)
        self._submitted += 1
        engine_id = f"{request.id}#{self._submitted}"
        if self.engine_pool is not None:
            self.engine_pool.submit(request.id, engine_id, prompts[0], sampling[0])
        else:
            from vllm import SamplingParams
            from vllm.inputs import TokensPrompt

            self.llm.llm_engine.add_request(engine_id, TokensPrompt(prompt_token_ids=prompts[0]),
                                            SamplingParams(**sampling[0]))
        self._pending[engine_id] = (request, protocol, opened[0])
        return engine_id

    def poll(self) -> list[tuple[str, Output]]:
        """One engine step (of every engine with requests pending): the submitted requests that finished in it, as
        (engine id, Output)."""
        if not self._pending:
            return []
        if self.engine_pool is not None:
            finished = self.engine_pool.poll()
        else:
            finished = [(result.request_id, result.outputs[0]) for result in self.llm.llm_engine.step()
                        if result.finished]
        done = []
        for engine_id, completion in finished:
            if engine_id in self._pending:
                request, protocol, opened = self._pending.pop(engine_id)
                done.append((engine_id, self._output(request, completion, protocol, opened)))
        return done

    def pending(self) -> int:
        """How many submitted requests have not come back from poll()."""
        return len(self._pending)

    def cache_tokens(self) -> int:
        """The KV cache in tokens (every engine's, together), for a runner that admits work by it."""
        if self.engine_pool is not None:
            return self.engine_pool.cache_tokens()
        cache = self.llm.llm_engine.vllm_config.cache_config
        return int(cache.num_gpu_blocks or 0) * int(cache.block_size)


def load(
    model_path: str,
    template_path: str | None,
    adapter: str = "gemma",
    gpu_memory_utilization: float | None = None,
    processor_source: str | None = None,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    decode: DecodeSpec | None = None,
    tool_template_path: str | None = None,
    engine: dict[str, Any] | None = None,
    template_bos: bool | None = None,
) -> Model:
    """processor_source defaults to the base model directory named by BASE_MODEL_DIR, the one place
    a processor config is guaranteed to exist in the task image. max_model_len is the benchmark
    protocol's context length, the engine is built for it once. engine: the resolved engine
    settings (evaluate.py resolves them: inference/engine_settings.py); None resolves the agent's
    own here, from the engine.json beside this package (its "agent" entry, the GPU found,
    ENGINE_SETTINGS) with gpu_memory_utilization the caller's last word, as an evaluate script of a
    benchmark's own asks. template_bos: None reads the model.json beside this package (true where
    there is none)."""
    if processor_source is None:
        processor_source = os.environ.get("BASE_MODEL_DIR")
    if engine is None:
        engine = resolve(TASK_DIR / "engine.json", side="agent",
                         last={"gpu_memory_utilization": gpu_memory_utilization})["settings"]
    if template_bos is None:
        model_file = TASK_DIR / "model.json"
        template_bos = (bool(json.loads(model_file.read_text()).get("template_bos", True))
                        if model_file.is_file() else True)
    return Model(
        model_path,
        template_path,
        adapter,
        engine["gpu_memory_utilization"],
        processor_source,
        max_model_len,
        decode,
        tool_template_path,
        engine,
        template_bos,
    )
