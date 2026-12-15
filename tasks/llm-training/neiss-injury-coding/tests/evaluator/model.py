"""A model behind vLLM, served the way the grader serves it. Only the weights are the
checkpoint's: the tokenizer and the chat template are the base model's, decoding is greedy in
bf16 with a fixed seed, and the requests are decoded in the order given, in one batch. A
checkpoint's own tokenizer files, chat template and generation config are never read.

Greedy decoding alone is not deterministic in vLLM: batched kernels and the prefix cache change
the arithmetic from one run to the next, enough to change the text of up to two thirds of a set's
replies and move a set's accuracy by up to one point. So vLLM's batch-invariant mode is on and the
prefix cache is off, which is what makes two measurements of one checkpoint give the same score.

    model = Model("/app/model")
    generations = model.generate(conversations, max_new_tokens=64)
    losses = model.document_losses(documents, max_tokens=1024)

    python3 -m evaluator.model /app/model

starts the server on a checkpoint, asks it one question and exits 0 when it replied: the quickest
way to see that a checkpoint can be served at all.

Written against vLLM 0.28.0.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from typing import Any

from . import base_model
from .scorers.bits_per_byte import Document, DocumentLoss, nats_to_bits

SEED = 0
DTYPE = "bfloat16"
BATCH_INVARIANT = "1"  # vLLM's VLLM_BATCH_INVARIANT, read when the engine is built
PROBE_QUESTION = "Name one colour."
PROBE_TOKENS = 16


@dataclass(frozen=True)
class Generation:
    text: str
    tokens: int
    finish: str


class Model:
    """One checkpoint, loaded once, with the base model's tokenizer and chat template."""

    def __init__(
        self,
        checkpoint_dir: str,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = base_model.MAX_MODEL_LEN,
    ) -> None:
        """max_model_len is the base model's own for every graded model. A longer one is only for
        measuring a model served after a long system prompt, as the deployed setup is."""
        os.environ["VLLM_BATCH_INVARIANT"] = BATCH_INVARIANT

        from transformers import AutoTokenizer
        from vllm import LLM

        self.checkpoint_dir = str(checkpoint_dir)
        self.tokenizer_dir = base_model.TOKENIZER_DIR
        self.chat_template = base_model.chat_template()
        self.max_model_len = max_model_len

        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_dir)
        self.tokenizer.chat_template = self.chat_template
        self.stop_token_ids = [
            self.tokenizer.convert_tokens_to_ids(token) for token in base_model.STOP_TOKENS
        ]
        if self.tokenizer.unk_token_id in self.stop_token_ids:
            raise ValueError(f"a stop token is not in the vocabulary: {base_model.STOP_TOKENS}")

        started = time.time()
        # generation_config="vllm": a checkpoint's generation_config.json is never read, so its
        # sampling settings, end tokens or max_new_tokens cannot change how it is served
        self.llm = LLM(
            model=self.checkpoint_dir,
            tokenizer=self.tokenizer_dir,
            generation_config="vllm",
            max_model_len=max_model_len,
            dtype=DTYPE,
            seed=SEED,
            limit_mm_per_prompt={"image": 0, "audio": 0},
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=True,
            enable_prefix_caching=False,
        )
        self.load_seconds = round(time.time() - started, 1)

    def render(self, messages: list[dict[str, str]]) -> list[int]:
        """The prompt's token ids. The template writes its own beginning-of-text token, so the
        rendered text is tokenised without special tokens and holds exactly one."""
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        token_ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]

        bos = self.tokenizer.bos_token_id
        if bos is not None and token_ids[:1] == [bos]:
            assert bos not in token_ids[1:], "expected one beginning-of-text token, the template's"
        return token_ids

    def generate(
        self,
        conversations: list[list[dict[str, str]]],
        max_new_tokens: int,
    ) -> list[Generation]:
        """Greedy completions, one per conversation, in order."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        prompts = [
            TokensPrompt(prompt_token_ids=self.render(messages)) for messages in conversations
        ]
        # generation stops on the base model's stop tokens and nothing else
        sampling = SamplingParams(
            temperature=0.0,
            max_tokens=max_new_tokens,
            stop_token_ids=self.stop_token_ids,
            ignore_eos=True,
            seed=SEED,
            skip_special_tokens=True,
        )

        outputs = self.llm.generate(prompts, sampling, use_tqdm=False)

        generations: list[Generation] = []
        for output in outputs:
            completion = output.outputs[0]
            generation = Generation(
                text=completion.text,
                tokens=len(completion.token_ids),
                finish=completion.finish_reason or "",
            )
            generations.append(generation)
        return generations

    def document_losses(self, documents: list[Document], max_tokens: int) -> list[DocumentLoss]:
        """Each document's loss in bits as raw text, no template: the first `max_tokens` of its
        tokens, after the beginning-of-text token when the tokenizer has one. Without one, the
        first token is context only, and its bytes are not counted."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        bos = self.tokenizer.bos_token_id
        prefix = [bos] if bos is not None else []
        token_lists = [
            self.tokenizer(document.text, add_special_tokens=False)["input_ids"][:max_tokens]
            for document in documents
        ]
        prompts = [TokensPrompt(prompt_token_ids=prefix + tokens) for tokens in token_lists]
        sampling = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1, seed=SEED)

        outputs = self.llm.generate(prompts, sampling, use_tqdm=False)

        losses: list[DocumentLoss] = []
        for document, tokens, output in zip(documents, token_lists, outputs, strict=True):
            prompt_ids = prefix + tokens
            # position 0 has no log-probability; every later token is predicted from the ones before
            nats = -sum(
                output.prompt_logprobs[position][prompt_ids[position]].logprob
                for position in range(1, len(prompt_ids))
            )
            predicted = tokens if prefix else tokens[1:]
            context_bytes = 0 if prefix else len(self.tokenizer.decode(tokens[:1]).encode())
            loss = DocumentLoss(
                id=document.id,
                bits=nats_to_bits(nats),
                bytes=len(self.tokenizer.decode(tokens).encode()) - context_bytes,
                tokens=len(predicted),
            )
            losses.append(loss)
        return losses

    def shutdown(self) -> None:
        """End vLLM's engine and its worker process on purpose. vLLM relies on interpreter
        teardown to stop its engine core, and that teardown can abort the process after the work
        is done ("terminate called without an active exception"), failing a measurement that had
        already finished."""
        import multiprocessing

        engine = getattr(self, "llm", None)
        core = getattr(getattr(engine, "llm_engine", None), "engine_core", None)
        for closer in (getattr(core, "shutdown", None), getattr(engine, "shutdown", None)):
            if callable(closer):
                try:
                    closer()
                except Exception:  # noqa: BLE001  a teardown that fails must not fail the result
                    pass
        self.llm = None
        for child in multiprocessing.active_children():
            child.terminate()

    def describe(self) -> dict[str, Any]:
        """What a result records about how the model was run."""
        import torch
        import transformers
        import vllm

        return {
            "checkpoint_dir": self.checkpoint_dir,
            "tokenizer_dir": self.tokenizer_dir,
            "base_model": f"{base_model.HF_REPO}@{base_model.REVISION}",
            "stop_token_ids": self.stop_token_ids,
            "max_model_len": self.max_model_len,
            "chat_template_sha256": base_model.CHAT_TEMPLATE_SHA256,
            "decoding": {
                "temperature": 0.0,
                "seed": SEED,
                "dtype": DTYPE,
                "enforce_eager": True,
                "batch_invariant": True,
                "prefix_caching": False,
            },
            "versions": {
                "vllm": str(vllm.__version__),
                "torch": str(torch.__version__),
                "transformers": str(transformers.__version__),
            },
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
            "load_seconds": self.load_seconds,
        }


def main() -> None:
    """Start the server on one checkpoint and ask it one question. The exit status is 0 only when
    the server came up and replied, which is what a caller in another process reads."""
    checkpoint_dir = sys.argv[1] if len(sys.argv) > 1 else "/app/model"
    model = Model(checkpoint_dir)
    conversation = [{"role": "user", "content": PROBE_QUESTION}]
    generations = model.generate([conversation], max_new_tokens=PROBE_TOKENS)
    print(f"served {checkpoint_dir} in {model.load_seconds} s: {generations[0].text!r}")
    model.shutdown()

    # the reply is printed: exit without the interpreter teardown that can abort after vLLM
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
