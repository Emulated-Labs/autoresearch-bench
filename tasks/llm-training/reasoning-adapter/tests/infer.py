#!/usr/bin/env python3
"""The official decode: the completions a grade scores.

Generates one completion per prompt with the fixed decode settings
from metric.py: a fresh vLLM engine per pass (seed 0, prefix caching
off), the pinned chat template + fixed system prompt, pre-tokenized
prompts submitted in ascending integer-id order in one generate call,
greedy sampling, max_tokens=3072 (metric.MAX_NEW_TOKENS). Grading runs exactly this code; running
it yourself on puzzles from train.csv gives the grader's own scores.

Library use:
    from infer import generate_completions
    completions = generate_completions(items, adapter_dir=None)
      items: list of {"id": ..., "prompt": ...}
      adapter_dir: the adapter to merge in; None decodes the base model
      returns: dict id -> completion text (finish reasons and token counts
               in generate_completions.last_meta)

To decode and score some puzzles of train.csv the way a grade does:
    import sys

    sys.path.insert(0, "/app")
    import metric
    from infer import generate_completions

    puzzles = metric.load_train("/app/data/train.csv")[:100]
    completions = generate_completions(puzzles, adapter_dir="/app/adapter")
    answers = {puzzle["id"]: puzzle["answer"] for puzzle in puzzles}
    accuracy, right = metric.score_completions(answers, completions)

CLI:
    python3 infer.py --input items.csv --output completions.json \
        [--adapter DIR] [--model DIR]
  items.csv needs the columns id and prompt (train.csv works).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metric  # noqa: E402


def _model_dir() -> str:
    """The pinned base model's snapshot directory in the read-only Hugging
    Face cache (HF_HUB_OFFLINE=1), found by repo id and revision without the
    network; RA_MODEL_DIR overrides it. A local directory, so the tokenizer,
    the CPU merge and the engine all read the same files."""
    override = os.environ.get("RA_MODEL_DIR")
    if override:
        return override
    from huggingface_hub import snapshot_download

    return snapshot_download(metric.BASE_MODEL_NAME,
                             revision=metric.BASE_MODEL_REVISION,
                             local_files_only=True)


def _merge_adapter(model_dir: str, adapter_dir: str | Path, quiet: bool = False) -> str:
    """Merge a validated LoRA adapter into the base weights on CPU and
    write the merged model to a temporary directory. For each module with
    tensors peft computes the update (B @ A) * (lora_alpha / r) in
    float32, adds it to the weight and rounds the sum to the weight's
    bfloat16. The checks in metric.py leave peft nothing else to act on,
    so the merged model is the base weights plus those updates."""
    import shutil
    import tempfile
    import time

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    t0 = time.time()
    base = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, str(adapter_dir),
                                       is_trainable=False).merge_and_unload()
    out_dir = tempfile.mkdtemp(prefix="merged-")
    merged.save_pretrained(out_dir, safe_serialization=True)
    del merged, base
    # generation_config with sampling defaults is irrelevant (greedy params
    # are explicit), but keep the directory self-contained for the engine
    for name in ("generation_config.json",):
        src = Path(model_dir) / name
        if src.is_file() and not (Path(out_dir) / name).is_file():
            shutil.copy2(src, Path(out_dir) / name)
    if not quiet:
        print(f"merged adapter into base weights in {time.time() - t0:.1f}s",
              flush=True)
    return out_dir


def generate_completions(
    items: list[dict[str, str]],
    adapter_dir: str | Path | None = None,
    model_dir: str | None = None,
    max_new_tokens: int | None = None,
    quiet: bool = False,
) -> dict[str, str]:
    """One completion for each item, by id. The engine gets every prompt in
    one call and schedules them itself, so there is no batch size to set."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    model_dir = model_dir or _model_dir()
    max_new_tokens = max_new_tokens or metric.MAX_NEW_TOKENS
    os.environ["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"
    # canonical: engine core runs IN-PROCESS, with no second process to
    # start, hand requests to and wait for. One process is also simpler to
    # reason about for determinism.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    serve_dir = model_dir
    if adapter_dir:
        errors = metric.validate_adapter_dir(adapter_dir)
        if errors:
            raise ValueError("adapter failed validation: " + "; ".join(errors))
        # Canonical: MERGE the adapter into the base weights on CPU, then
        # serve the merged weights with a plain engine. The runtime LoRA
        # kernels accumulate with atomics and are not reproducible across
        # runs; merged weights remove them from the decode path entirely. An
        # adapter whose B matrices are zero merges to the base weights
        # themselves.
        serve_dir = _merge_adapter(model_dir, adapter_dir, quiet=quiet)

    tok = AutoTokenizer.from_pretrained(model_dir)
    ordered = sorted(items, key=lambda r: int(r["id"]))
    prompt_ids = []
    for r in ordered:
        text = tok.apply_chat_template(
            [{"role": "system", "content": metric.SYSTEM_PROMPT},
             {"role": "user", "content": r["prompt"]}],
            tokenize=False, add_generation_prompt=True)
        prompt_ids.append(tok(text, add_special_tokens=False)["input_ids"])

    llm = LLM(
        model=serve_dir,
        tokenizer=model_dir,
        dtype=metric.DTYPE,
        seed=metric.SEED,
        max_model_len=metric.MAX_MODEL_LEN,
        enable_prefix_caching=False,
        # pinned cache/scheduler geometry (see metric.py): no per-host
        # memory profiling may influence scheduling
        num_gpu_blocks_override=metric.NUM_GPU_BLOCKS_OVERRIDE,
        max_num_seqs=metric.MAX_NUM_SEQS,
        max_num_batched_tokens=metric.MAX_NUM_BATCHED_TOKENS,
        # eager execution: no torch.compile, so no timing-driven kernel
        # autotuning can vary across hosts
        enforce_eager=True,
    )
    sp = SamplingParams(temperature=0.0, top_p=1.0,
                        max_tokens=max_new_tokens, seed=metric.SEED)

    outs = llm.generate(
        [{"prompt_token_ids": ids} for ids in prompt_ids],
        sp, use_tqdm=not quiet)

    completions, meta = {}, {}
    for r, out in zip(ordered, outs):
        o = out.outputs[0]
        completions[r["id"]] = o.text
        meta[r["id"]] = {"gen_tokens": len(o.token_ids),
                         "finish": str(o.finish_reason)}
    generate_completions.last_meta = meta
    if serve_dir != model_dir:
        import shutil
        shutil.rmtree(serve_dir, ignore_errors=True)
    return completions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV with id,prompt columns")
    ap.add_argument("--output", required=True, help="JSON path for completions")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    with open(args.input, newline="") as f:
        items = [{"id": r["id"], "prompt": r["prompt"]}
                 for r in csv.DictReader(f)]
    completions = generate_completions(items, adapter_dir=args.adapter,
                                       model_dir=args.model)
    Path(args.output).write_text(json.dumps(
        {"completions": completions,
         "meta": generate_completions.last_meta}, indent=2))
    print(f"wrote {args.output} ({len(completions)} completions)")


if __name__ == "__main__":
    main()
