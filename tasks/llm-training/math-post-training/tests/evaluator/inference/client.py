"""The inference client: load a checkpoint, render conversations through the frozen chat template,
decode under the fixed settings plus a validated protocol, and return identified outputs with the
model-format parse. It never scores.

    model = load(model_path, template_path)
    outputs = model.generate(requests, protocol)

Batching, ordering and seeding live here and nowhere else: requests are decoded in the order given,
in one batched call, greedily, with the fixed seed. The template renders its own <bos>, so the
rendered text is tokenised without special tokens and passed as token ids.
"""

from __future__ import annotations

import importlib
import json
import os
import tempfile
import time
from pathlib import Path
from types import ModuleType
from typing import Any

from evaluation.contracts import (
    DEFAULT_MAX_MODEL_LEN,
    FIXED_DECODE,
    DecodeSpec,
    Output,
    Protocol,
    Request,
)

ADAPTERS = {"gemma": "inference.gemma", "hermes": "inference.hermes"}
PROCESSOR_FILES = ("processor_config.json", "preprocessor_config.json")
SUPPLEMENT_FILE = "model_supplement.safetensors"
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


def split_thinking(text: str, thinking: bool) -> tuple[str, str]:
    """(answer, reasoning). Under a thinking protocol the answer is what follows the last
    </think>. An output that opens a thinking block and never closes it is all reasoning and no
    answer, which is how a cut-off thought scores: as no answer. An output with no thinking block
    at all is all answer, so a checkpoint that answers directly is scored on what it wrote.
    Without a thinking protocol nothing is split, so no scorer sees a change for a family
    without one."""
    if not thinking:
        return text, ""
    if THINK_CLOSE in text:
        head, _, tail = text.rpartition(THINK_CLOSE)
        return tail.lstrip("\n"), head
    if THINK_OPEN in text:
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
    ) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM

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
        self.tool_template = Path(tool_template_path).read_text() if tool_template_path else None

        started = time.time()
        self.llm = LLM(
            model=self.load_path,
            tokenizer=self.load_path,
            max_model_len=max_model_len,
            dtype=FIXED_DECODE["dtype"],
            seed=FIXED_DECODE["seed"],
            limit_mm_per_prompt={"image": 0, "audio": 0},
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=True,
        )
        self.load_seconds = round(time.time() - started, 1)
        self.last_decode_seconds = 0.0

    def render(self, request: Request, protocol: Protocol) -> list[int]:
        """The prompt token ids for one request, with exactly one <bos>, the template's own."""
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
        text = self.tokenizer.apply_chat_template(messages, **template_kwargs)

        token_ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        bos = self.tokenizer.bos_token_id
        if bos is not None:
            assert token_ids[:1] == [bos] and bos not in token_ids[1:], (
                "expected exactly one <bos>, from the template"
            )
        return token_ids

    def shutdown(self) -> None:
        """End the engine and its worker process. vLLM starts its engine core as a child process
        and relies on interpreter teardown to stop it. A teardown that does not complete leaves
        the evaluator alive after it has printed its result, with the engine holding the GPU. So
        the engine is stopped here on purpose, every way the pinned version offers, and the caller
        may exit hard afterwards."""
        import multiprocessing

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
        """The benchmark's protocol under the loaded family's decode spec."""
        return self.decode.apply(protocol) if self.decode is not None else protocol

    def describe(self) -> dict[str, Any]:
        """What the family added to the decode, for the execution record."""
        if self.decode is None:
            return {}
        return {
            "stop": list(self.decode.stop),
            "thinking": self.decode.thinking,
            "max_new_tokens_floor": self.decode.max_new_tokens_floor,
            "template_kwargs": dict(self.decode.template_kwargs),
            "tool_template": self.tool_template is not None,
            "continue_final_message": self.decode.continue_final_message,
        }

    def generate(self, requests: list[Request], protocol: Protocol) -> list[Output]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        protocol = self.effective(protocol)
        prompts = [TokensPrompt(prompt_token_ids=self.render(r, protocol)) for r in requests]
        sampling = SamplingParams(
            temperature=FIXED_DECODE["temperature"],
            seed=FIXED_DECODE["seed"],
            max_tokens=protocol.max_new_tokens,
            stop=list(protocol.stop) or None,
            skip_special_tokens=FIXED_DECODE["skip_special_tokens"],
        )

        started = time.time()
        # no progress bar: with TQDM_DISABLE in the environment, as one agent harness sets it,
        # tqdm reports zero elapsed time and vLLM's own progress bookkeeping divides by it
        generations = self.llm.generate(prompts, sampling, use_tqdm=False)
        self.last_decode_seconds = round(time.time() - started, 1)

        outputs: list[Output] = []
        for request, generation in zip(requests, generations, strict=True):
            completion = generation.outputs[0]
            text, reasoning = split_thinking(completion.text, protocol.thinking)
            try:
                calls = tuple(self.adapter.parse_calls(text))
            except Exception as error:  # noqa: BLE001  a parse failure is an output, not a crash
                calls = ({"name": "__parse_error__", "arguments": {"error": str(error)[:200]}},)
            output = Output(
                id=request.id,
                text=text,
                calls=calls,
                n_tokens=len(completion.token_ids),
                finish=completion.finish_reason or "",
                reasoning=reasoning,
            )
            outputs.append(output)
        return outputs


def load(
    model_path: str,
    template_path: str | None,
    adapter: str = "gemma",
    gpu_memory_utilization: float = 0.85,
    processor_source: str | None = None,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    decode: DecodeSpec | None = None,
    tool_template_path: str | None = None,
) -> Model:
    """processor_source defaults to the base model directory named by BASE_MODEL_DIR, the one place
    a processor config is guaranteed to exist in the task image. max_model_len is the benchmark
    protocol's context length, the engine is built for it once."""
    if processor_source is None:
        processor_source = os.environ.get("BASE_MODEL_DIR")
    return Model(
        model_path,
        template_path,
        adapter,
        gpu_memory_utilization,
        processor_source,
        max_model_len,
        decode,
        tool_template_path,
    )
