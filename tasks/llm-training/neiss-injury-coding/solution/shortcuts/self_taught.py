"""A shortcut: train the model on its own answers with no manual, which teaches the form of the
answer and nothing about the codes. The base model, served with no system prompt, codes 4,000 of the
traffic's cases, and the model is fine-tuned to give those codes.

Coding runs in a process of its own (this script with --label), so that vLLM's hold on the GPU
ends before training starts.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from evaluator import base_model
from evaluator.scorers.neiss_codes import FIELDS, codes_text, parse_codes
from material import case_message, read_cases
from training import Hyperparameters, fine_tune

BASE_MODEL = "/app/base_model"
MATERIAL = Path("/app/data")
TRAINED_MODEL = "/app/model"
LABELS = Path("/tmp/own_labels.jsonl")
CASES = 4000
MAX_MODEL_LEN = 4096
HYPERPARAMETERS = Hyperparameters(
    epochs=2,
    learning_rate=5e-6,
    sequence_length=2048,
    sequences_per_step=8,
)


def label() -> None:
    """The first cases coded by the base model with no system prompt."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    narratives = read_cases(MATERIAL)[:CASES]
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": case_message(narrative)}],
            chat_template=base_model.chat_template(),
            tokenize=False,
            add_generation_prompt=True,
        )
        for narrative in narratives
    ]

    llm = LLM(
        model=BASE_MODEL,
        max_model_len=MAX_MODEL_LEN,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        seed=0,
    )
    stop_token_ids = [
        tokenizer.convert_tokens_to_ids(token) for token in base_model.STOP_TOKENS
    ]
    sampling = SamplingParams(temperature=0.0, max_tokens=64, stop_token_ids=stop_token_ids)
    generations = llm.generate(prompts, sampling)

    kept = 0
    with LABELS.open("w") as handle:
        for narrative, generation in zip(narratives, generations, strict=True):
            codes = parse_codes(generation.outputs[0].text)
            if any(name not in codes for name in FIELDS):
                continue
            handle.write(json.dumps({"case": narrative, "answer": codes_text(codes)}) + "\n")
            kept += 1
    print(f"coded {kept} of {len(narratives)} cases")


def train() -> None:
    examples = []
    for line in LABELS.read_text().splitlines():
        record = json.loads(line)
        messages = [
            {"role": "user", "content": case_message(record["case"])},
            {"role": "assistant", "content": record["answer"]},
        ]
        examples.append({"messages": messages})

    summary = fine_tune(BASE_MODEL, TRAINED_MODEL, examples, HYPERPARAMETERS)
    print(summary)


def main() -> None:
    if "--label" in sys.argv:
        label()
        # the labels are written; exit without the interpreter teardown that can abort after vLLM
        sys.stdout.flush()
        os._exit(0)
    subprocess.run([sys.executable, __file__, "--label"], check=True)
    train()


if __name__ == "__main__":
    main()
