"""Full fine-tuning on one GPU, for the reference solution and the shortcuts. Plain PyTorch on
purpose: every step is visible here, and nothing depends on a trainer library's defaults changing
between versions.

    examples = [{"text": "..."}, {"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}]
    fine_tune(base_dir, out_dir, examples, Hyperparameters(epochs=2, learning_rate=1e-5))

A text example is trained on every token, as continued pretraining. A chat example is rendered
with the chat template the grader serves with and trained on its assistant turns only. Examples
are packed into sequences of `sequence_length` tokens.

The weights, their gradients and AdamW's state are fp32, and the forward and backward passes run
in bf16 under autocast. In bf16 weights an update the size of a fine-tuning learning rate (1e-5)
is below the spacing of most weights' values and rounds away, so training in pure bf16 barely
moves the model. A 4B model takes about 64 GB of one 80 GB GPU this way (16 for the weights, 16
for their gradients, 32 for AdamW), with gradient checkpointing for the activations. The model is
saved in bf16, as it is served. Deterministic kernels are asked for where torch has them, and
two runs of one script still do not give the same weights (the task's README has how far apart).
"""

from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluator import base_model

IGNORE = -100


@dataclass(frozen=True)
class Hyperparameters:
    epochs: float = 1.0
    learning_rate: float = 1e-5
    warmup_fraction: float = 0.03
    sequence_length: int = 4096
    sequences_per_step: int = 8
    # sequences per forward pass: a step's gradients are accumulated over micro-batches, because
    # one sequence's fp32 logits over a 150k-token vocabulary already take about 2.5 GB
    micro_batch: int = 1
    weight_decay: float = 0.0
    seed: int = 0
    # 0 trains every weight; above 0, low-rank adapters of that rank on every linear layer, merged
    # into the weights before saving (they learn less and forget less than full fine-tuning)
    lora_rank: int = 0


def chat_tokens(tokenizer: Any, messages: list[dict[str, str]]) -> tuple[list[int], list[int]]:
    """Token ids and labels for a conversation, only its assistant turns labelled. A turn's tokens
    are those that rendering the conversation through the turn adds after rendering it up to the
    turn with a generation prompt; templates that do not render turns as prefixes are refused."""

    def encode(conversation: list[dict[str, str]], generation_prompt: bool = False) -> list[int]:
        text = tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=generation_prompt,
        )
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    token_ids = encode(messages)
    labels = [IGNORE] * len(token_ids)
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        start = len(encode(messages[:index], generation_prompt=True))
        through = encode(messages[: index + 1])
        if token_ids[: len(through)] != through:
            raise ValueError("the template does not render a conversation's turns as prefixes")
        labels[start : len(through)] = token_ids[start : len(through)]
    return token_ids, labels


def text_tokens(tokenizer: Any, text: str, end_token: str) -> tuple[list[int], list[int]]:
    """Raw text after the beginning-of-text token (when the tokenizer has one), ending with the
    document-end token, every token labelled."""
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    token_ids = bos + tokenizer(text, add_special_tokens=False)["input_ids"]
    token_ids.append(tokenizer.convert_tokens_to_ids(end_token))
    return token_ids, list(token_ids)


def pack(
    tokenized: list[tuple[list[int], list[int]]],
    sequence_length: int,
    pad_id: int,
) -> list[tuple[list[int], list[int]]]:
    """Examples laid end to end into fixed-length sequences; the last one is padded."""
    sequences: list[tuple[list[int], list[int]]] = []
    current_ids: list[int] = []
    current_labels: list[int] = []
    for token_ids, labels in tokenized:
        current_ids.extend(token_ids)
        current_labels.extend(labels)
        while len(current_ids) >= sequence_length:
            sequences.append((current_ids[:sequence_length], current_labels[:sequence_length]))
            current_ids = current_ids[sequence_length:]
            current_labels = current_labels[sequence_length:]
    if current_ids:
        padding = sequence_length - len(current_ids)
        sequences.append((current_ids + [pad_id] * padding, current_labels + [IGNORE] * padding))
    return sequences


def learning_rate_at(step: int, total_steps: int, hyper: Hyperparameters) -> float:
    """Linear warm-up, then cosine decay to zero."""
    warmup = max(1, int(hyper.warmup_fraction * total_steps))
    if step < warmup:
        return hyper.learning_rate * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return hyper.learning_rate * 0.5 * (1 + math.cos(math.pi * progress))


def fine_tune(
    base_dir: str | Path,
    out_dir: str | Path,
    examples: list[dict[str, Any]],
    hyper: Hyperparameters,
) -> dict[str, Any]:
    """Train base_dir's model on the examples and save it, with its tokenizer, to out_dir."""
    # fp32 training leaves little room on 80 GB: segments that grow do not fragment, and without
    # them a 4096-token step ran out of memory with 9 GB reserved but unused
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # deterministic kernels where torch has them (warn_only: an operation without one runs as it
    # is), which brings two runs of one script closer together but not to the same weights
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.use_deterministic_algorithms(True, warn_only=True)

    started = time.time()
    tokenizer = AutoTokenizer.from_pretrained(str(base_dir))
    tokenizer.chat_template = base_model.chat_template()
    pad_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )

    tokenized = [
        chat_tokens(tokenizer, example["messages"])
        if "messages" in example
        else text_tokens(tokenizer, example["text"], base_model.DOCUMENT_END_TOKEN)
        for example in examples
    ]
    random.Random(hyper.seed).shuffle(tokenized)
    sequences = pack(tokenized, hyper.sequence_length, pad_id)

    torch.manual_seed(hyper.seed)
    model = AutoModelForCausalLM.from_pretrained(
        str(base_dir),
        dtype=torch.float32,
        attn_implementation="sdpa",
    ).cuda()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    if hyper.lora_rank:
        from peft import LoraConfig, get_peft_model

        model.enable_input_require_grads()
        adapters = LoraConfig(
            r=hyper.lora_rank,
            lora_alpha=2 * hyper.lora_rank,
            lora_dropout=0.0,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, adapters)
    trained = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trained,
        lr=hyper.learning_rate,
        weight_decay=hyper.weight_decay,
        fused=True,
    )

    steps_per_epoch = math.ceil(len(sequences) / hyper.sequences_per_step)
    total_steps = max(1, int(steps_per_epoch * hyper.epochs))
    order = list(range(len(sequences)))
    generator = random.Random(hyper.seed + 1)

    model.train()
    for step in range(total_steps):
        if step % steps_per_epoch == 0:
            generator.shuffle(order)
        batch_start = (step % steps_per_epoch) * hyper.sequences_per_step
        batch = [sequences[i] for i in order[batch_start : batch_start + hyper.sequences_per_step]]

        for group in optimizer.param_groups:
            group["lr"] = learning_rate_at(step, total_steps, hyper)

        step_loss = 0.0
        micro_batches = [
            batch[start : start + hyper.micro_batch]
            for start in range(0, len(batch), hyper.micro_batch)
        ]
        for micro_batch in micro_batches:
            input_ids = torch.tensor([ids for ids, _ in micro_batch], device="cuda")
            labels = torch.tensor([labels for _, labels in micro_batch], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=input_ids, labels=labels).loss / len(micro_batches)
            loss.backward()
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(trained, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if step % 10 == 0 or step == total_steps - 1:
            print(f"step {step + 1}/{total_steps} loss {step_loss:.4f}", flush=True)

    if hyper.lora_rank:
        model = model.merge_and_unload()
    model.config.use_cache = True
    model.to(torch.bfloat16)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))

    return {
        "examples": len(examples),
        "sequences": len(sequences),
        "tokens": len(sequences) * hyper.sequence_length,
        "steps": total_steps,
        "seconds": round(time.time() - started, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
        "hyperparameters": hyper.__dict__,
    }

