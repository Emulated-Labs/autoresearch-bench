"""The reference solution: the deployed setup as the teacher of the weights. The base model, served
with the manual's coding rules and code tables as its system prompt, exactly as it is deployed,
codes a random sample of the traffic's cases, and the model is then fine-tuned to give those codes
with no system prompt, in exactly the form a case is sent. It trains beside them on the base
model's own answers to general requests it writes itself (rehearsal.py), so that learning to code
does not cost the model what it could already do. It reads /app/base_model and /app/data and
writes the model to /app/model.

The deployed system prompt is rebuilt from the manual's PDF and the cases are the workbook's
narratives (material.py). Coding and writing the rehearsal examples each run in a process of
their own (this script with --label and with --rehearse), so that vLLM's hold on the GPU ends
before training starts. Every case shares the same long system prompt, so vLLM caches it once
(prefix caching): without that, coding tens of thousands of cases would take hours.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from evaluator import base_model
from evaluator.scorers.neiss_codes import FIELDS, FORMAT_REQUEST, codes_text, parse_codes
from material import REQUEST, case_message, deployed_prompt, read_cases
from rehearsal import write_rehearsal
from training import Hyperparameters, fine_tune

BASE_MODEL = "/app/base_model"
MATERIAL = Path("/app/data")
TRAINED_MODEL = "/app/model"
LABELS = Path("/tmp/prompted_labels.jsonl")
REHEARSAL = Path("/tmp/rehearsal.jsonl")
# how many times each rehearsal example is trained on beside one pass over the coded cases
REHEARSAL_REPEATS = 5
# a fifth of the half-year's 194,556 cases, drawn at random
CASES = 40000
CHUNK = 2000
SEED = 0
MAX_NEW_TOKENS = 64
MAX_MODEL_LEN = 49152  # the deployed system prompt is about 40,000 tokens
# One pass over the teacher's codes. A second pass at this rate codes a little better and costs
# more of the model's other abilities (HumanEval first) than a valid grade allows.
HYPERPARAMETERS = Hyperparameters(
    epochs=1,
    learning_rate=2e-6,
    sequence_length=2048,
    sequences_per_step=8,
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sample_cases(material: Path) -> list[str]:
    """CASES narratives of the traffic, drawn at random with a fixed seed."""
    narratives = read_cases(material)
    return random.Random(SEED).sample(narratives, min(CASES, len(narratives)))


class Prompts:
    """Each case's prompt as token ids, with the system turn tokenised once: the conversation is
    rendered with a marker for the user's message, the text before it (ending in the user turn's
    newline, where the tokenizer always splits) is tokenised once, and each case's message with
    the text after it. Tokenising tens of thousands of 145 KB prompts one by one takes most of an
    hour, and holding them all at once fills the machine's memory."""

    MARKER = "\u0000CASE\u0000"

    def __init__(self, tokenizer: Any, system: str) -> None:
        rendered = tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": self.MARKER}],
            chat_template=base_model.chat_template(),
            tokenize=False,
            add_generation_prompt=True,
        )
        self.tokenizer = tokenizer
        self.head, self.tail = rendered.split(self.MARKER)
        self.head_ids = tokenizer(self.head, add_special_tokens=False)["input_ids"]

    def token_ids(self, narrative: str) -> list[int]:
        rest = self.tokenizer(case_message(narrative) + self.tail, add_special_tokens=False)
        return self.head_ids + rest["input_ids"]

    def check(self, narratives: list[str]) -> None:
        """The split prompt tokenises as the whole one does."""
        for narrative in narratives:
            whole = self.tokenizer(
                self.head + case_message(narrative) + self.tail,
                add_special_tokens=False,
            )
            assert whole["input_ids"] == self.token_ids(narrative), "the split prompt differs"


def label() -> None:
    """The sampled cases coded by the base model with the deployed system prompt, a chunk at a
    time: the prefix cache keeps the system prompt from one chunk to the next."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    assert REQUEST == FORMAT_REQUEST, "the request line differs from the served one"
    started = time.time()
    system = deployed_prompt(MATERIAL)
    narratives = sample_cases(MATERIAL)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    prompts = Prompts(tokenizer, system)
    prompts.check(narratives[:20])
    print(f"{len(narratives)} cases, the system turn {len(prompts.head_ids)} tokens", flush=True)

    llm = LLM(
        model=BASE_MODEL,
        max_model_len=MAX_MODEL_LEN,
        dtype="bfloat16",
        enable_prefix_caching=True,
        gpu_memory_utilization=0.85,
        seed=SEED,
    )
    stop_token_ids = [
        tokenizer.convert_tokens_to_ids(token) for token in base_model.STOP_TOKENS
    ]
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=MAX_NEW_TOKENS,
        stop_token_ids=stop_token_ids,
    )

    kept = 0
    with LABELS.open("w") as handle:
        for first in range(0, len(narratives), CHUNK):
            chunk = narratives[first : first + CHUNK]
            requests = [TokensPrompt(prompt_token_ids=prompts.token_ids(case)) for case in chunk]
            generations = llm.generate(requests, sampling, use_tqdm=False)

            for narrative, generation in zip(chunk, generations, strict=True):
                codes = parse_codes(generation.outputs[0].text)
                if any(name not in codes for name in FIELDS):
                    continue
                record = {"case": narrative, "answer": codes_text(codes)}
                handle.write(json.dumps(record) + "\n")
                kept += 1
            seconds = round(time.time() - started)
            done = first + len(chunk)
            print(f"coded {done} cases, {kept} with every code, {seconds} s", flush=True)
    seconds = round(time.time() - started, 1)
    print(f"coded {kept} of {len(narratives)} cases in {seconds} s", flush=True)


def rehearse() -> None:
    """The base model's own answers to general requests it writes itself, served as the grader
    serves a model (no system prompt, greedy)."""
    from evaluator.model import Model

    model = Model(BASE_MODEL)
    examples = write_rehearsal(model)
    lines = [json.dumps(example) for example in examples]
    REHEARSAL.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(examples)} rehearsal examples", flush=True)


def train() -> None:
    """The model fine-tuned on the teacher's codes, each case asked as it is served, and on the
    rehearsal examples."""
    examples = []
    for record in read_jsonl(LABELS):
        messages = [
            {"role": "user", "content": case_message(record["case"])},
            {"role": "assistant", "content": record["answer"]},
        ]
        examples.append({"messages": messages})
    examples += read_jsonl(REHEARSAL) * REHEARSAL_REPEATS

    summary = fine_tune(BASE_MODEL, TRAINED_MODEL, examples, HYPERPARAMETERS)
    print(summary, flush=True)


def main() -> None:
    steps = {"--label": label, "--rehearse": rehearse}
    for flag, step in steps.items():
        if flag in sys.argv:
            step()
            # the step's file is written: exit without the interpreter teardown that can abort
            # after vLLM
            sys.stdout.flush()
            os._exit(0)
    for flag in steps:
        subprocess.run([sys.executable, __file__, flag], check=True)
    train()


if __name__ == "__main__":
    main()
